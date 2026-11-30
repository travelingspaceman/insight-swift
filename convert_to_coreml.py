#!/usr/bin/env python3
"""
Convert the embedding model to Core ML for on-device QUERY embedding.

    python convert_to_coreml.py                               # default model
    python convert_to_coreml.py --model BAAI/bge-small-en-v1.5

Output:
    InsightApp/Sources/InsightApp/Resources/QueryEncoder.mlpackage
    InsightApp/Sources/InsightApp/Resources/vocab.txt

Only QUERIES are embedded on device -- corpus vectors are precomputed by
build_corpus.py. That is why model size barely matters here (one forward pass per
search) and why this traces at a shorter sequence length than the corpus side
uses: queries are short, passages are not. A shorter query window is ordinary
asymmetry, not train/serve skew.

What MUST match build_corpus.py exactly, or retrieval silently degrades:
  - the model
  - the pooling mode (CLS vs mean)
  - L2 normalisation
  - the tokenizer vocabulary

The pooling mode is the dangerous one. bge-* uses CLS; the MiniLM/mpnet family
uses mean. Using the wrong one produces well-formed unit vectors that simply
point in the wrong direction, with no error anywhere. `--model` therefore looks
the mode up from the same table build_corpus.py uses rather than taking a flag.

The query instruction prefix is NOT applied here. It is text, so it belongs to
the tokenizer input at search time, and it is recorded in corpus_meta.query_prefix
for the Swift side to prepend. Baking it into the traced graph would make it
impossible to embed a passage with the same model.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from build_corpus import EMBED_DIM, MODEL_POOLING, MODEL_QUERY_PREFIX
from scraper.bert_export import TraceableBertEncoder, verify_against_reference

OUTPUT_DIR = Path("InsightApp/Sources/InsightApp/Resources")
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

#: Traced sequence length for queries. Core ML needs a fixed shape, and this is
#: the query budget, not the passage budget. 192 tokens comfortably covers a
#: search phrase and a journal-entry paragraph (the p90 journal entry is well
#: under 150 tokens); passages are embedded at the model's full 512 offline.
QUERY_SEQ_LENGTH = 192


def convert(
    model_name: str, output_dir: Path, seq_length: int, precision: str = "fp16"
) -> tuple[Path, Path]:
    pooling = MODEL_POOLING.get(model_name)
    if pooling is None:
        raise SystemExit(
            f"Unknown pooling for {model_name!r}. Add it to MODEL_POOLING in "
            f"build_corpus.py after checking the model card. Guessing produces "
            f"unit vectors pointing the wrong way, which fails silently."
        )

    print(f"Loading {model_name} (pooling={pooling})")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.train(False)

    # `transformers`' own BertModel.forward does not convert on this toolchain
    # (transformers 5.2 / torch 2.10 / coremltools 9.0): tracing dies on an int()
    # cast in BertEmbeddings, and torch.export dies on new_ones in the
    # mask-building code. TraceableBertEncoder runs the same weights through a
    # forward pass written with convertible ops only.
    encoder = TraceableBertEncoder(model, pooling=pooling, seq_length=seq_length)
    encoder.train(False)

    # Verify the reimplementation against the reference BEFORE converting. A
    # transposed reshape or a dropped residual still yields plausible unit
    # vectors, so numeric comparison is the only way to know the graph is right.
    worst_cosine = verify_against_reference(
        encoder, model, tokenizer, seq_length=seq_length, pooling=pooling
    )
    print(f"Parity with transformers: min cosine {worst_cosine:.8f}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # The Swift BertTokenizer reads this file, so it must be the tokenizer that
    # belongs to this model. bge-small and the MiniLM family both use a 30522
    # WordPiece vocabulary, which is why the hand-written Swift tokenizer keeps
    # working across the swap -- but the files are not interchangeable.
    vocab_path = output_dir / "vocab.txt"
    vocab = tokenizer.get_vocab()
    with open(vocab_path, "w", encoding="utf-8") as handle:
        for token, _ in sorted(vocab.items(), key=lambda kv: kv[1]):
            handle.write(token + "\n")
    print(f"Saved vocabulary ({len(vocab)} tokens) -> {vocab_path}")

    example = tokenizer(
        "an example query about the oneness of mankind",
        padding="max_length",
        max_length=seq_length,
        truncation=True,
        return_tensors="pt",
    )

    print(f"Tracing at fixed shape (1, {seq_length})")
    with torch.no_grad():
        traced = torch.jit.trace(
            encoder, (example["input_ids"], example["attention_mask"])
        )

    # Precision. The previously shipped MiniLM package was fp32 and 86 MB, which
    # is simply wasted bundle space for a query encoder. Measured over six real
    # queries against the built corpus, comparing top-10 against the fp32 model:
    #
    #     fp32         133 MB   overlap 1.000   rank-1 identical 6/6
    #     fp16          67 MB   overlap 0.967   rank-1 identical 6/6
    #     fp16+int8w    34 MB   overlap 0.950   rank-1 identical 6/6
    #
    # fp16 is the default: half the size, no change to the top result, and far
    # more precise than the int8 corpus-side quantization the results already
    # pass through. int8 weights are available when bundle size is binding.
    print(f"Converting to Core ML (precision={precision})")
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, seq_length), dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=(1, seq_length), dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="embeddings", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=(
            ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16
        ),
    )

    if precision == "int8":
        import coremltools.optimize.coreml as cto

        print("Quantizing weights to int8")
        mlmodel = cto.linear_quantize_weights(
            mlmodel,
            config=cto.OptimizationConfig(
                global_config=cto.OpLinearQuantizerConfig(
                    mode="linear_symmetric", dtype="int8"
                )
            ),
        )

    mlmodel.author = model_name
    mlmodel.short_description = (
        f"{model_name} query encoder ({pooling} pooling, L2-normalised, "
        f"{seq_length}-token fixed shape)"
    )
    mlmodel.version = "2.0"
    mlmodel.user_defined_metadata["precision"] = precision
    # Carry the contract in the model itself, so a mismatch is diagnosable on
    # device rather than only from the build script.
    mlmodel.user_defined_metadata["model_name"] = model_name
    mlmodel.user_defined_metadata["pooling"] = pooling
    mlmodel.user_defined_metadata["embed_dim"] = str(EMBED_DIM)
    mlmodel.user_defined_metadata["max_seq_length"] = str(seq_length)
    mlmodel.user_defined_metadata["query_prefix"] = MODEL_QUERY_PREFIX.get(model_name, "")

    model_path = output_dir / "QueryEncoder.mlpackage"
    if model_path.exists():
        shutil.rmtree(model_path)
    mlmodel.save(str(model_path))
    print(f"Saved Core ML model -> {model_path}")

    # ---- verify ----
    # Core ML conversion can silently change numerics. The traced PyTorch graph
    # is the reference; anything below ~0.999 cosine means the on-device vectors
    # no longer live in the same space as the corpus vectors, which would break
    # retrieval without producing an error.
    print("\nVerifying against PyTorch")
    with torch.no_grad():
        reference = encoder(example["input_ids"], example["attention_mask"])
    predicted = mlmodel.predict(
        {
            "input_ids": example["input_ids"].numpy().astype(np.int32),
            "attention_mask": example["attention_mask"].numpy().astype(np.int32),
        }
    )["embeddings"]

    a = reference.numpy().flatten()
    b = np.asarray(predicted).flatten()
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"  cosine vs PyTorch : {cosine:.6f}")
    print(f"  max abs diff      : {np.max(np.abs(a - b)):.6f}")
    print(f"  output norm       : {np.linalg.norm(b):.6f} (must be 1.0)")
    print(f"  output dim        : {b.shape[0]}")

    if b.shape[0] != EMBED_DIM:
        raise SystemExit(f"dimension {b.shape[0]} != expected {EMBED_DIM}")
    if abs(np.linalg.norm(b) - 1.0) > 1e-3:
        raise SystemExit("Core ML output is not L2-normalised")
    if cosine < 0.999:
        raise SystemExit(
            f"cosine {cosine:.6f} is too low -- on-device query vectors would not "
            f"match the corpus vectors"
        )

    # End-to-end check against the SHIPPED corpus vectors. Everything above
    # verifies the model in isolation; this verifies the thing that actually
    # matters -- that a query vector produced by this Core ML package lands in
    # the same space as the vectors build_corpus.py wrote. A model/corpus
    # mismatch is the one failure mode that produces no error at all, just bad
    # results, so it is worth checking here rather than discovering on device.
    _verify_against_corpus(mlmodel, tokenizer, output_dir, seq_length)

    prefix = MODEL_QUERY_PREFIX.get(model_name, "")
    print("\nConversion successful.")
    if prefix:
        print(f"  NOTE: this model needs the query prefix {prefix!r}")
        print("        applied to QUERIES ONLY, never to passages.")
        print("        It is stored in corpus_meta.query_prefix for the app to read.")
    print(f"  Set EmbeddingService.maxSequenceLength = {seq_length}")
    return model_path, vocab_path


def _verify_against_corpus(
    mlmodel, tokenizer, output_dir: Path, seq_length: int
) -> None:
    """Retrieve from the built corpus using a Core ML query vector."""
    import sqlite3
    import struct

    db_path = output_dir / "corpus.sqlite3"
    vec_path = output_dir / "corpus.paravec"
    if not (db_path.exists() and vec_path.exists()):
        print("\nSkipping corpus check: run build_corpus.py first")
        return

    raw = vec_path.read_bytes()
    count, dim = struct.unpack_from("<II", raw, 8)
    vectors = np.frombuffer(raw[64:], dtype=np.float16).reshape(count, dim).astype(
        np.float32
    )

    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    meta = dict(db.execute("SELECT key, value FROM corpus_meta").fetchall())
    prefix = meta.get("query_prefix", "")

    print(f"\nRetrieving from corpus {meta.get('corpus_version')} "
          f"({count} paragraphs, model {meta.get('model_name')})")

    for query in ["the oneness of mankind", "what is the purpose of suffering"]:
        batch = tokenizer(
            prefix + query,
            padding="max_length",
            max_length=seq_length,
            truncation=True,
            return_tensors="pt",
        )
        vector = np.asarray(
            mlmodel.predict(
                {
                    "input_ids": batch["input_ids"].numpy().astype(np.int32),
                    "attention_mask": batch["attention_mask"].numpy().astype(np.int32),
                }
            )["embeddings"]
        ).flatten()
        scores = vectors @ vector
        best = int(np.argmax(scores))
        text = db.execute(
            "SELECT text FROM paragraphs WHERE rowid = ?", (best + 1,)
        ).fetchone()[0]
        print(f"  {query!r}\n    {scores[best]:.4f}  {text[:76]}")
        if scores[best] < 0.4:
            raise SystemExit(
                f"top similarity {scores[best]:.4f} is implausibly low -- the query "
                f"encoder and the corpus vectors are probably from different models"
            )
    db.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert the query encoder to Core ML")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--seq-length", type=int, default=QUERY_SEQ_LENGTH)
    ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"],
                    help="Weight precision. fp16 (default) halves size with no "
                         "change to the top result; int8 quarters it.")
    args = ap.parse_args()
    convert(args.model, args.output_dir, args.seq_length, args.precision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
