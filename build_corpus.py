#!/usr/bin/env python3
"""
Build the shipped corpus artifacts.

    python build_corpus.py --corpus-version 2026.12.1

Replaces the ingest_xhtml.py + generate_embeddings.py pair and the 69 MB
base64-in-JSON `embeddings.json`. Emits three files into the app's Resources:

    corpus.sqlite3   metadata, text, contentless FTS5 index, sentence offsets,
                     and the v1 -> v2 document_id migration map
    corpus.paravec   paragraph vectors, float16
    corpus.sentvec   sentence vectors, int8 with one global scale

The app reads all three directly out of the bundle, read-only and mmap'd, so
there is no first-launch import: today's build parses 69 MB of JSON and writes
~100 MB into Application Support before the user can search.

Stages
------
  parse (cached) -> classify/chunk -> assign ids -> split sentences
  -> embed paragraphs -> embed sentences -> quantize -> write artifacts
  -> build migration map -> assert -> report

Embeddings are cached by (model, folded text) in data/corpus/embed_cache.sqlite.
The classifier and chunker get iterated on many times; without the cache every
iteration re-embeds ~119k texts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scraper.chunker import Chunk, assert_invariants, combine_paragraphs
from scraper.classify import chrome_reason
from scraper.corpus_ids import (
    MIN_RESOLUTION,
    assign_ids,
    build_migration_map,
)
from scraper.normalize import NORMALIZER_VERSION, assert_pure_ascii, fold
from scraper.parse_cache import load_sections
from scraper.sentences import Sentence, assert_offsets, split_sentences

EMBED_DIM = 384

#: Must match Author.rawValue in InsightApp/Sources/InsightApp/Models/Author.swift.
#: Swift parses the stored string with `Author(rawValue:)`, falling back to
#: `.other` -- which silently drops the paragraph out of every author filter. So
#: an unknown author string is a build failure, not a warning.
VALID_AUTHORS = {
    "Bahá'u'lláh",
    "'Abdu'l-Bahá",
    "The Báb",
    "Shoghi Effendi",
    "Universal House of Justice",
    "Compilations",
    "Other",
}
AUTHOR_ORDER = [
    "Bahá'u'lláh",
    "'Abdu'l-Bahá",
    "The Báb",
    "Shoghi Effendi",
    "Universal House of Justice",
    "Compilations",
    "Other",
]

#: Pooling strategies. bge-* and granite-* use CLS; the MiniLM/mpnet family uses
#: mean. Getting this wrong produces plausible-looking vectors that retrieve
#: badly, with no error anywhere.
MODEL_POOLING = {
    "sentence-transformers/paraphrase-MiniLM-L6-v2": "mean",
    "sentence-transformers/all-MiniLM-L6-v2": "mean",
    "BAAI/bge-small-en-v1.5": "cls",
    "thenlper/gte-small": "mean",
    "Snowflake/snowflake-arctic-embed-s": "cls",
}

#: Instruction prefix applied to QUERIES ONLY, never to passages. bge and
#: arctic-embed are trained with it; applying it to passages degrades retrieval.
#: Recorded in corpus_meta so the Swift query path uses the right one.
MODEL_QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "Snowflake/snowflake-arctic-embed-s": "Represent this sentence for searching relevant passages: ",
}

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RESOURCES = Path("InsightApp/Sources/InsightApp/Resources")
EMBED_CACHE = Path("data/corpus/embed_cache.sqlite")

VEC_MAGIC = b"IVEC"
VEC_HEADER_BYTES = 64
DTYPE_F16 = 1
DTYPE_I8 = 2


# ---------------------------------------------------------------------------
# Binary vector files
# ---------------------------------------------------------------------------


def write_vector_file(path: Path, matrix: np.ndarray, dtype_tag: int, scale: float) -> None:
    """
    Write a vector matrix with the 64-byte header the Swift side expects.

    The header is 64 bytes rather than the 40 the fields need, so that the
    payload begins 64-byte aligned. mmap returns page-aligned memory and 64
    divides the page size, which is what makes reading the payload as Float16 or
    Float well-defined; at an odd offset it would be undefined behaviour.
    """
    payload = matrix.tobytes(order="C")
    header = bytearray(VEC_HEADER_BYTES)
    struct.pack_into("<4sHHII f I Q", header, 0,
                     VEC_MAGIC, 1, dtype_tag, matrix.shape[0], matrix.shape[1],
                     scale, 0, len(payload))
    header[32:64] = hashlib.sha256(payload).digest()
    path.write_bytes(bytes(header) + payload)


def quantize_int8(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Symmetric int8 quantization with a single global scale.

    Per-vector scales are unnecessary here: the vectors are L2-normalized, and
    because RRF fuses on *ranks* the scale has no effect on ordering at all. It
    exists only so the UI can show a cosine-like number. One global float saves a
    gather in the inner product loop and a second code path in Swift.
    """
    peak = float(np.abs(matrix).max())
    scale = peak / 127.0
    quantized = np.clip(np.rint(matrix / scale), -127, 127).astype(np.int8)
    return quantized, scale


# ---------------------------------------------------------------------------
# Embedding, with an on-disk cache
# ---------------------------------------------------------------------------


class EmbeddingCache:
    """Cache embeddings by (model, folded text) so classifier iteration is cheap."""

    def __init__(self, path: Path, model_name: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS vectors ("
            "  key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        self.db.commit()
        # Namespacing by model is essential: without it, swapping the embedding
        # model silently serves vectors from the previous one.
        self.model_name = model_name

    def _key(self, text: str) -> str:
        digest = hashlib.sha1(
            f"{self.model_name}\x00{fold(text)}".encode("utf-8")
        ).hexdigest()
        return digest

    def get_many(self, texts: list[str]) -> dict[int, np.ndarray]:
        found: dict[int, np.ndarray] = {}
        keys = [self._key(t) for t in texts]
        # Chunk the IN clause to stay under SQLite's variable limit.
        for start in range(0, len(keys), 800):
            window = keys[start : start + 800]
            placeholders = ",".join("?" * len(window))
            rows = dict(
                self.db.execute(
                    f"SELECT key, vector FROM vectors WHERE key IN ({placeholders})",
                    window,
                ).fetchall()
            )
            for offset, key in enumerate(window):
                blob = rows.get(key)
                if blob is not None:
                    found[start + offset] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put_many(self, texts: list[str], vectors: np.ndarray) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO vectors(key, vector) VALUES (?, ?)",
            [
                (self._key(t), vectors[i].astype(np.float32).tobytes())
                for i, t in enumerate(texts)
            ],
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()


#: Texts embedded between cache commits. Small enough that a crash loses
#: seconds of work rather than minutes, large enough that commit overhead is
#: negligible. Each commit is also where the MPS allocator cache is released.
EMBED_COMMIT_CHUNK = 2048


def default_batch_size(max_seq_length: int) -> int:
    """
    Pick a batch size from the model's sequence length.

    Attention memory is O(batch x heads x seq^2), so the 128 -> 512 token move
    raises per-item cost ~16x. A batch of 64 that is comfortable for a 6-layer
    256-token MiniLM will exhaust MPS on a 12-layer 512-token bge-small. Scaling
    inversely with seq^2 keeps peak allocation roughly constant.
    """
    if max_seq_length >= 512:
        return 16
    if max_seq_length >= 384:
        return 24
    if max_seq_length >= 256:
        return 32
    return 64


def _release_accelerator_memory() -> None:
    """Return cached allocator blocks to the OS between chunks.

    Without this, MPS holds freed blocks in its private pool and peak footprint
    grows across a long run even though live tensors do not.
    """
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best-effort cleanup, never fatal
        pass


def embed_texts(
    texts: list[str],
    model_name: str,
    cache: EmbeddingCache | None,
    *,
    batch_size: int | None = None,
    device: str | None = None,
    label: str = "",
) -> np.ndarray:
    """
    Embed texts, L2-normalized, float32, using the cache where possible.

    Passages are embedded WITHOUT any instruction prefix -- the prefix belongs to
    queries only (see MODEL_QUERY_PREFIX).

    Work is committed to the cache every EMBED_COMMIT_CHUNK texts, so an
    interrupted or OOM-killed run resumes instead of starting over. On an
    out-of-memory error the batch size is halved and the chunk retried, down to
    1, which is slow but always completes.
    """
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)

    cached = cache.get_many(texts) if cache else {}
    todo = [i for i in range(len(texts)) if i not in cached]
    for i, vector in cached.items():
        out[i] = vector
    print(f"  {label}: {len(cached)} cached, {len(todo)} to embed")

    if todo:
        from sentence_transformers import SentenceTransformer

        pooling = MODEL_POOLING.get(model_name)
        if pooling is None:
            raise SystemExit(
                f"Unknown pooling for {model_name!r}. Add it to MODEL_POOLING "
                f"after checking the model card -- guessing produces vectors "
                f"that look fine and retrieve badly."
            )
        model = SentenceTransformer(model_name, device=device)
        if model.get_sentence_embedding_dimension() != EMBED_DIM:
            raise SystemExit(
                f"{model_name} has dimension "
                f"{model.get_sentence_embedding_dimension()}, expected {EMBED_DIM}. "
                f"The binary format and size budget assume {EMBED_DIM}."
            )

        # Verify the pooling we recorded in corpus_meta is the pooling the model
        # actually uses. A CLS/mean mismatch produces vectors that look fine and
        # retrieve badly, with no error anywhere.
        actual = _detect_pooling(model)
        if actual and actual != pooling:
            raise SystemExit(
                f"MODEL_POOLING says {pooling!r} for {model_name} but the model "
                f"uses {actual!r}. Fix MODEL_POOLING."
            )

        if batch_size is None:
            batch_size = default_batch_size(model.max_seq_length)
        print(f"  {label}: device={model.device} max_seq={model.max_seq_length} "
              f"batch={batch_size}")

        started = time.time()
        done = 0
        for chunk_start in range(0, len(todo), EMBED_COMMIT_CHUNK):
            indices = todo[chunk_start : chunk_start + EMBED_COMMIT_CHUNK]
            pending = [texts[i] for i in indices]

            vectors = _encode_with_oom_retry(
                model, pending, batch_size, label=f"{label} chunk {chunk_start}"
            )

            for position, index in enumerate(indices):
                out[index] = vectors[position]
            if cache:
                # Commit before moving on, so an interruption here costs this
                # chunk only.
                cache.put_many(pending, vectors)

            done += len(indices)
            elapsed = time.time() - started
            rate = done / elapsed if elapsed else 0
            remaining = (len(todo) - done) / rate if rate else 0
            print(f"    {label}: {done}/{len(todo)} "
                  f"({rate:.0f}/s, ~{remaining / 60:.1f} min left)", flush=True)
            _release_accelerator_memory()

        print(f"  {label}: embedded {len(todo)} in {time.time() - started:.0f}s")

    # The whole retrieval design assumes unit vectors: a plain dot product is
    # then cosine similarity, which is what the Swift sgemv kernel computes.
    norms = np.linalg.norm(out, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise SystemExit(
            f"{label}: vectors are not unit length "
            f"(min {norms.min():.4f}, max {norms.max():.4f})"
        )
    return out


def _detect_pooling(model) -> str | None:
    """Read the actual pooling mode out of the SentenceTransformer modules."""
    for module in model:
        getter = getattr(module, "get_config_dict", None)
        if getter is None:
            continue
        config = getter()
        if "pooling_mode_cls_token" in config:
            if config.get("pooling_mode_cls_token"):
                return "cls"
            if config.get("pooling_mode_mean_tokens"):
                return "mean"
    return None


def _encode_with_oom_retry(model, texts: list[str], batch_size: int, *, label: str):
    """
    Encode one chunk, halving the batch size on out-of-memory and retrying.

    MPS reports exhaustion as a generic RuntimeError mentioning "out of memory",
    so the error is matched on message rather than type.
    """
    size = batch_size
    while True:
        try:
            return model.encode(
                texts,
                batch_size=size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or size == 1:
                raise
            size = max(1, size // 2)
            print(f"    {label}: out of memory, retrying at batch={size}", flush=True)
            _release_accelerator_memory()


# ---------------------------------------------------------------------------
# SQLite schema
# ---------------------------------------------------------------------------

SCHEMA = """
PRAGMA page_size = 8192;
PRAGMA journal_mode = OFF;

CREATE TABLE corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE works (
  work_rowid INTEGER PRIMARY KEY,
  work_id    TEXT NOT NULL UNIQUE,
  work_path  TEXT NOT NULL,
  work_title TEXT NOT NULL,
  author     TEXT NOT NULL
);

-- INVARIANT: rowid is 1..N contiguous, so paragraph vector row index == rowid-1.
CREATE TABLE paragraphs (
  rowid        INTEGER PRIMARY KEY,
  document_id  TEXT NOT NULL UNIQUE,
  work_rowid   INTEGER NOT NULL REFERENCES works(work_rowid),
  section_num  INTEGER NOT NULL,
  anchor_id    TEXT,
  order_start  INTEGER NOT NULL,
  order_end    INTEGER NOT NULL,
  word_count   INTEGER NOT NULL,
  author_ord   INTEGER NOT NULL,
  is_apparatus INTEGER NOT NULL DEFAULT 0,
  text         TEXT NOT NULL
);
CREATE INDEX paragraphs_loc ON paragraphs(work_rowid, section_num, order_start);
CREATE INDEX paragraphs_author ON paragraphs(author_ord);

-- Contentless: the text lives in `paragraphs`, and sentence offsets give better
-- highlighting than snippet()/highlight() would. An external-content table would
-- need a duplicate text_fold column (~20 MB) for no gain.
CREATE VIRTUAL TABLE paragraphs_fts USING fts5(
  text_fold,
  content='',
  tokenize='porter unicode61 remove_diacritics 2',
  prefix='2 3 4'
);

-- INVARIANT: rowid is 1..M contiguous, so sentence vector index == rowid-1.
-- Sentence TEXT is deliberately not stored; slice paragraphs.text by the offsets.
CREATE TABLE sentences (
  rowid           INTEGER PRIMARY KEY,
  paragraph_rowid INTEGER NOT NULL,
  ordinal         INTEGER NOT NULL,
  utf16_start     INTEGER NOT NULL,
  utf16_len       INTEGER NOT NULL
);
CREATE INDEX sentences_parent ON sentences(paragraph_rowid, ordinal);

CREATE TABLE id_migration (
  old_document_id TEXT PRIMARY KEY,
  new_document_id TEXT
);
"""


@dataclass
class ParagraphRecord:
    document_id: str
    work_id: str
    chunk: Chunk
    sentences: list[Sentence]


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the shipped corpus artifacts")
    ap.add_argument("--input-dir", type=Path, default=Path("data/sections"))
    ap.add_argument("--out-dir", type=Path, default=RESOURCES)
    ap.add_argument("--corpus-version", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--baseline", type=Path, default=Path("paragraphs.json"),
                    help="Shipped corpus, for the migration-resolution gate")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true",
                    help="Build the database only; vectors are written as zeros. "
                         "For iterating on chunking without paying for embedding.")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Embedding batch size. Defaults to a value derived from "
                         "the model's sequence length; lower it if the GPU runs "
                         "out of memory.")
    ap.add_argument("--device", default=None,
                    help="torch device (mps, cuda, cpu). Default: auto. Use cpu "
                         "to avoid GPU memory limits at the cost of speed.")
    args = ap.parse_args()

    if not args.input_dir.exists():
        print(f"error: {args.input_dir} not found. Run: python -m scraper.download")
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- parse + chunk + ids + sentences ----------------
    print("== parse ==")
    works: dict[str, object] = {}
    for section in load_sections(args.input_dir):
        if section.work_id in works:
            works[section.work_id].paragraphs.extend(section.paragraphs)
        else:
            works[section.work_id] = section

    print("\n== chunk ==")
    records: list[ParagraphRecord] = []
    migration: dict[str, str | None] = {}
    chrome_dropped: dict[str, int] = {}
    work_rows: dict[str, tuple[str, str, str]] = {}

    for work_id, work in sorted(works.items()):
        paragraphs = sorted(work.paragraphs, key=lambda p: (p.section_num, p.order))

        for p in paragraphs:
            reason = chrome_reason(p.text)
            if reason:
                chrome_dropped[reason] = chrome_dropped.get(reason, 0) + 1

        chunks = combine_paragraphs(paragraphs)
        assert_invariants(chunks, paragraphs)   # deep-link invariant, every work

        assigned = assign_ids(work_id, chunks)
        migration.update(build_migration_map(work_id, paragraphs, assigned))
        work_rows[work_id] = (work.work_path, work.title, work.author)

        for document_id, chunk in assigned:
            sentences = split_sentences(chunk.text)
            assert_offsets(chunk.text, sentences)   # round-trip + coverage
            assert_pure_ascii(fold(chunk.text), chunk.text)
            records.append(ParagraphRecord(document_id, work_id, chunk, sentences))

    total_sentences = sum(len(r.sentences) for r in records)
    print(f"  {len(records)} paragraphs, {total_sentences} sentences, "
          f"{len(work_rows)} works")
    print(f"  chrome dropped: {sum(chrome_dropped.values())} source paragraphs")
    for reason, count in sorted(chrome_dropped.items(), key=lambda kv: -kv[1]):
        print(f"    {reason:22} {count:6d}")

    # ---------------- build gates ----------------
    print("\n== gates ==")
    failures: list[str] = []

    ids = [r.document_id for r in records]
    if len(ids) != len(set(ids)):
        failures.append(f"duplicate document_ids: {len(ids) - len(set(ids))}")

    authors = {author for _, _, author in work_rows.values()}
    unknown = authors - VALID_AUTHORS
    if unknown:
        failures.append(
            f"author strings not in Author.rawValue: {sorted(unknown)} -- "
            f"Swift would map these to .other and drop them from every filter"
        )

    tiny = [r for r in records if r.chunk.word_count < 8]
    if tiny:
        failures.append(f"{len(tiny)} chunks under 8 words")

    anchored = sum(1 for r in records if r.chunk.anchor_id)
    if anchored / len(records) < 0.90:
        failures.append(f"only {100 * anchored / len(records):.1f}% of chunks anchored")

    if not 20_000 < len(records) < 23_500:
        failures.append(f"paragraph count {len(records)} outside expected band")

    if args.baseline.exists():
        shipped = [p["document_id"] for p in json.loads(args.baseline.read_text())]
        relinked = sum(1 for s in shipped if migration.get(s))
        explained = sum(
            1 for s in shipped if s in migration and migration[s] is None
        )
        resolution = (relinked + explained) / len(shipped)
        print(f"  migration: {relinked} relinked, {explained} dropped as chrome, "
              f"{len(shipped) - relinked - explained} unresolved "
              f"({100 * resolution:.2f}%)")
        if resolution < MIN_RESOLUTION:
            failures.append(
                f"migration resolution {100 * resolution:.2f}% below "
                f"{100 * MIN_RESOLUTION}% -- shipping would orphan saved paragraphs"
            )
        valid_ids = set(ids)
        broken = [o for o, n in migration.items() if n is not None and n not in valid_ids]
        if broken:
            failures.append(f"{len(broken)} migration targets do not exist")
    else:
        print(f"  warning: {args.baseline} absent, migration gate skipped")

    print(f"  anchored {100 * anchored / len(records):.1f}%, "
          f"authors {len(authors)} all valid" if not unknown else "")
    if failures:
        print("\nBUILD FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("  all gates passed")

    # ---------------- embed ----------------
    print(f"\n== embed ({args.model}) ==")
    cache = None if args.no_cache else EmbeddingCache(EMBED_CACHE, args.model)

    if args.skip_embeddings:
        print("  --skip-embeddings: writing zero vectors")
        para_vectors = np.zeros((len(records), EMBED_DIM), dtype=np.float32)
        sent_vectors = np.zeros((total_sentences, EMBED_DIM), dtype=np.float32)
        para_scale = sent_scale = 1.0
        sent_q = sent_vectors.astype(np.int8)
    else:
        para_vectors = embed_texts(
            [r.chunk.text for r in records], args.model, cache,
            batch_size=args.batch_size, device=args.device, label="paragraphs",
        )
        sent_vectors = embed_texts(
            [s.text for r in records for s in r.sentences],
            args.model, cache,
            batch_size=args.batch_size, device=args.device, label="sentences",
        )
        sent_q, sent_scale = quantize_int8(sent_vectors)
        para_scale = 1.0

        # Quantization error check: int8 must not perturb ranking. Cosine between
        # the original and dequantized vectors should be ~1.
        sample = np.random.default_rng(0).choice(
            len(sent_vectors), size=min(2000, len(sent_vectors)), replace=False
        )
        dequantized = sent_q[sample].astype(np.float32) * sent_scale
        similarity = np.sum(dequantized * sent_vectors[sample], axis=1) / (
            np.linalg.norm(dequantized, axis=1) + 1e-12
        )
        print(f"  int8 fidelity: mean cos {similarity.mean():.5f}, "
              f"min {similarity.min():.5f}")
        if similarity.min() < 0.99:
            print("  warning: int8 quantization error is higher than expected")

    if cache:
        cache.close()

    # ---------------- write artifacts ----------------
    print("\n== write ==")
    db_path = args.out_dir / "corpus.sqlite3"
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)

    work_rowids: dict[str, int] = {}
    for index, (work_id, (work_path, title, author)) in enumerate(
        sorted(work_rows.items()), start=1
    ):
        work_rowids[work_id] = index
        db.execute(
            "INSERT INTO works(work_rowid, work_id, work_path, work_title, author) "
            "VALUES (?,?,?,?,?)",
            (index, work_id, work_path, title, author),
        )

    author_ord = {name: i for i, name in enumerate(AUTHOR_ORDER)}
    sentence_rowid = 0
    for rowid, record in enumerate(records, start=1):
        chunk = record.chunk
        author = work_rows[record.work_id][2]
        db.execute(
            "INSERT INTO paragraphs(rowid, document_id, work_rowid, section_num, "
            " anchor_id, order_start, order_end, word_count, author_ord, "
            " is_apparatus, text) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (rowid, record.document_id, work_rowids[record.work_id],
             chunk.section_num, chunk.anchor_id, chunk.order_start, chunk.order_end,
             chunk.word_count, author_ord[author], int(chunk.is_apparatus),
             chunk.text),
        )
        db.execute(
            "INSERT INTO paragraphs_fts(rowid, text_fold) VALUES (?,?)",
            (rowid, fold(chunk.text)),
        )
        for sentence in record.sentences:
            sentence_rowid += 1
            db.execute(
                "INSERT INTO sentences(rowid, paragraph_rowid, ordinal, "
                " utf16_start, utf16_len) VALUES (?,?,?,?,?)",
                (sentence_rowid, rowid, sentence.ordinal,
                 sentence.utf16_start, sentence.utf16_len),
            )

    db.executemany(
        "INSERT INTO id_migration(old_document_id, new_document_id) VALUES (?,?)",
        list(migration.items()),
    )

    para_path = args.out_dir / "corpus.paravec"
    sent_path = args.out_dir / "corpus.sentvec"
    write_vector_file(para_path, para_vectors.astype(np.float16), DTYPE_F16, para_scale)
    write_vector_file(sent_path, sent_q, DTYPE_I8, sent_scale)

    meta = {
        "corpus_version": args.corpus_version,
        "model_name": args.model,
        "pooling": MODEL_POOLING.get(args.model, "mean"),
        "query_prefix": MODEL_QUERY_PREFIX.get(args.model, ""),
        "embed_dim": str(EMBED_DIM),
        "normalizer_version": str(NORMALIZER_VERSION),
        "paragraph_count": str(len(records)),
        "sentence_count": str(sentence_rowid),
        "para_scale": repr(para_scale),
        "sent_scale": repr(sent_scale),
        "paravec_sha256": hashlib.sha256(para_path.read_bytes()[VEC_HEADER_BYTES:]).hexdigest(),
        "sentvec_sha256": hashlib.sha256(sent_path.read_bytes()[VEC_HEADER_BYTES:]).hexdigest(),
    }
    db.executemany(
        "INSERT INTO corpus_meta(key, value) VALUES (?,?)", list(meta.items())
    )
    db.commit()
    db.execute("VACUUM")
    db.close()

    # ---------------- verify what we wrote ----------------
    print("\n== verify ==")
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    paragraph_count = db.execute("SELECT COUNT(*) FROM paragraphs").fetchone()[0]
    contiguous = db.execute(
        "SELECT MIN(rowid), MAX(rowid), COUNT(*) FROM paragraphs"
    ).fetchone()
    if contiguous != (1, paragraph_count, paragraph_count):
        print(f"  FAIL: paragraph rowids not contiguous: {contiguous}")
        return 1
    sentence_contiguous = db.execute(
        "SELECT MIN(rowid), MAX(rowid), COUNT(*) FROM sentences"
    ).fetchone()
    if sentence_contiguous != (1, sentence_rowid, sentence_rowid):
        print(f"  FAIL: sentence rowids not contiguous: {sentence_contiguous}")
        return 1
    print(f"  rowids contiguous: paragraphs 1..{paragraph_count}, "
          f"sentences 1..{sentence_rowid}")

    # The FTS index must actually answer the query that the old pipeline could
    # not: a diacritic-free, apostrophe-free spelling of a revealed name.
    for probe in ["bahaullah", "abdulbaha", "kitabiiqan"]:
        hits = db.execute(
            "SELECT COUNT(*) FROM paragraphs_fts WHERE paragraphs_fts MATCH ?",
            (f'"{probe}"',),
        ).fetchone()[0]
        status = "ok" if hits else "FAIL"
        print(f"  fts {probe!r}: {hits} hits [{status}]")
        if not hits:
            return 1

    # Sentence offsets must slice correctly out of the stored text.
    checked = 0
    for rowid, text in db.execute(
        "SELECT rowid, text FROM paragraphs ORDER BY rowid LIMIT 500"
    ):
        units = text.encode("utf-16-le")
        for start, length in db.execute(
            "SELECT utf16_start, utf16_len FROM sentences WHERE paragraph_rowid=?",
            (rowid,),
        ):
            fragment = units[2 * start : 2 * (start + length)].decode("utf-16-le")
            if not fragment.strip():
                print(f"  FAIL: empty sentence slice in paragraph {rowid}")
                return 1
            checked += 1
    print(f"  sentence slices verified: {checked}")
    db.close()

    print("\n== artifacts ==")
    total = 0
    for path in (db_path, para_path, sent_path):
        size = path.stat().st_size
        total += size
        print(f"  {path.name:18} {size / 1e6:8.1f} MB")
    print(f"  {'total':18} {total / 1e6:8.1f} MB")
    legacy = args.out_dir / "embeddings.json"
    if legacy.exists():
        print(f"  (replaces {legacy.name}, {legacy.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
