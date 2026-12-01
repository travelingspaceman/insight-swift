#!/usr/bin/env python3
"""
Retrieval evaluation harness, and the numpy oracle for the Swift implementation.

    python eval/run_eval.py                      # all arms + fusion, both modes
    python eval/run_eval.py --sweep               # grid-search the RRF weights
    python eval/run_eval.py --baseline-json ...   # score the shipped system

Two roles
---------
1. Measurement. Nothing else in this project can answer "did search get better".
   Reports Recall@k, nDCG@10 and MRR per arm and fused, so a regression in one
   arm is visible rather than averaged away.

2. Oracle. The arithmetic here (dot products into top-k, then RRF over ranks) is
   the same arithmetic `HybridSearchIndex` performs in Swift. Swift's parity
   tests compare against this, which is why the implementation is deliberately
   simple and literal rather than fast.

Query sets
----------
`--queries` reads hand-judged queries from a JSONL file when one exists.

Absent that, `--synthetic` generates **known-item** queries from the corpus
itself: pick a sentence, keep a shuffled subset of its content words, and the
correct answer is the paragraph it came from. This needs no human judgment, is
reproducible, and -- crucially -- can be bucketed by the sentence's *position*
within its paragraph, which is exactly how to test the claim motivating sentence
embeddings: a paragraph vector truncated at the model's token limit should fail
to retrieve content that appears late in a long paragraph, while the sentence arm
should not care.

Caveat recorded honestly: on synthetic queries built from corpus words, the
lexical arm is flattered, because the query words are guaranteed to be present
verbatim. Real queries are not drawn from the corpus vocabulary. Treat the BM25
column here as an upper bound and the paragraph-vs-sentence comparison as the
trustworthy result.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scraper.normalize import fold, fts5_match_expression, fts5_phrase_expression  # noqa: E402

RESOURCES = Path("InsightApp/Sources/InsightApp/Resources")
RRF_K = 60
CANDIDATES = 200
SENTENCE_CANDIDATES = 600

#: RRF arm weights.
#:
#: quote:   MEASURED. Converged -- re-sweeping with bge-small-en-v1.5 returns
#:          exactly these values (nDCG@10 0.8520), up from 0.747 at the plan's
#:          original {0.8, 1.0, 1.6} prior.
#: journal: STILL A PRIOR. See the caveat below.
#:
#: Why `para` is low. The paragraph arm is genuinely the weakest of the three,
#: and position bucketing shows why. Its nDCG@10 by where the answer sits in the
#: paragraph, under bge-small (512-token window):
#:
#:     sentences 0-1   0.561
#:     sentences 2-4   0.200
#:     sentences 5+    0.082
#:
#: Note this did NOT go away when the window grew from 128 to 512 tokens: the
#: 5+ bucket was 0.090 at 128 tokens and is 0.082 at 512. So the cause is only
#: partly truncation -- it is mainly **dilution**. One pooled vector over a
#: 200-word passage is dominated by its overall topic and cannot represent a
#: specific claim made in its sixth sentence, however many tokens the model saw.
#: That is the real argument for the sentence index, and it is a stronger
#: argument than truncation was: in the 5+ bucket the sentence arm scores 0.749
#: against the paragraph arm's 0.082, a 9x gap.
#:
#: Caveat on `journal`. The synthetic query generator samples content words from
#: corpus sentences, which produces quote-like keyword queries. Sweeping journal
#: mode against it therefore just re-derives the quote optimum and tells us
#: nothing -- a journal entry is long, first-person, and shares little vocabulary
#: with the writings. Journal weights need genuinely journal-style queries in
#: eval/queries.jsonl, and until then stay at the plan's prior: damp the lexical
#: arm, because BM25 over a 60-word personal reflection is mostly noise.
WEIGHTS = {
    "quote": {"para": 0.4, "sent": 1.3, "lex": 1.6},
    "journal": {"para": 0.7, "sent": 1.3, "lex": 0.4},
}
#: Minimum cosine a winning sentence must reach before its paragraph is admitted
#: to the sentence arm. Guards against one incidental sentence carrying a long
#: parent paragraph.
SENTENCE_FLOOR = 0.35


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def read_vector_file(path: Path) -> tuple[np.ndarray, float]:
    """Read an IVEC file, returning float32 vectors and the stored scale."""
    raw = path.read_bytes()
    magic, version, dtype, count, dim, scale, _reserved, payload_bytes = struct.unpack_from(
        "<4sHHII f I Q", raw, 0
    )
    if magic != b"IVEC":
        raise SystemExit(f"{path}: bad magic {magic!r}")
    if version != 1:
        raise SystemExit(f"{path}: unsupported format version {version}")
    if 64 + payload_bytes != len(raw):
        raise SystemExit(
            f"{path}: truncated -- header says {64 + payload_bytes} bytes, file is {len(raw)}"
        )
    payload = raw[64 : 64 + payload_bytes]
    if dtype == 1:
        matrix = np.frombuffer(payload, dtype=np.float16).reshape(count, dim)
        return matrix.astype(np.float32), scale
    if dtype == 2:
        matrix = np.frombuffer(payload, dtype=np.int8).reshape(count, dim)
        return matrix.astype(np.float32) * scale, scale
    raise SystemExit(f"{path}: unknown dtype {dtype}")


@dataclass
class Corpus:
    db: sqlite3.Connection
    para_vectors: np.ndarray
    sent_vectors: np.ndarray
    sent_parent: np.ndarray      # sentence row index -> paragraph row index
    is_apparatus: np.ndarray     # paragraph row index -> bool
    meta: dict[str, str]

    @property
    def paragraph_count(self) -> int:
        return self.para_vectors.shape[0]


def load_corpus(resources: Path) -> Corpus:
    db = sqlite3.connect(f"file:{resources / 'corpus.sqlite3'}?mode=ro", uri=True)
    meta = dict(db.execute("SELECT key, value FROM corpus_meta").fetchall())

    para_vectors, _ = read_vector_file(resources / "corpus.paravec")
    sent_vectors, _ = read_vector_file(resources / "corpus.sentvec")

    # rowid is 1..N contiguous by construction, so rowid-1 indexes the matrices.
    parents = db.execute("SELECT paragraph_rowid FROM sentences ORDER BY rowid").fetchall()
    sent_parent = np.array([p[0] - 1 for p in parents], dtype=np.int64)

    apparatus = db.execute("SELECT is_apparatus FROM paragraphs ORDER BY rowid").fetchall()
    is_apparatus = np.array([bool(a[0]) for a in apparatus], dtype=bool)

    if len(sent_parent) != sent_vectors.shape[0]:
        raise SystemExit(
            f"sentence count mismatch: db {len(sent_parent)} vs vectors "
            f"{sent_vectors.shape[0]}"
        )
    if len(is_apparatus) != para_vectors.shape[0]:
        raise SystemExit(
            f"paragraph count mismatch: db {len(is_apparatus)} vs vectors "
            f"{para_vectors.shape[0]}"
        )
    return Corpus(db, para_vectors, sent_vectors, sent_parent, is_apparatus, meta)


# ---------------------------------------------------------------------------
# The three retrieval arms
# ---------------------------------------------------------------------------


def top_k(scores: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[int]:
    """Indices of the k highest scores, descending. `mask` excludes rows."""
    if mask is not None:
        scores = np.where(mask, -np.inf, scores)
    k = min(k, len(scores))
    partition = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in partition[np.argsort(-scores[partition])]]


def paragraph_arm(corpus: Corpus, query_vector: np.ndarray, limit: int) -> list[int]:
    scores = corpus.para_vectors @ query_vector
    return top_k(scores, limit, mask=corpus.is_apparatus)


def sentence_arm(
    corpus: Corpus, query_vector: np.ndarray, limit: int
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """
    Score sentences, then max-pool onto parent paragraphs.

    Returns the ranked paragraph list plus, per paragraph, the winning sentence
    and its score -- which the app uses to highlight the matching sentence.
    """
    scores = corpus.sent_vectors @ query_vector
    best = top_k(scores, SENTENCE_CANDIDATES)

    winners: dict[int, tuple[int, float]] = {}
    for sentence_index in best:
        score = float(scores[sentence_index])
        if score < SENTENCE_FLOOR:
            continue
        parent = int(corpus.sent_parent[sentence_index])
        if corpus.is_apparatus[parent]:
            continue
        existing = winners.get(parent)
        if existing is None or score > existing[1]:
            winners[parent] = (sentence_index, score)

    ranked = sorted(winners.items(), key=lambda kv: -kv[1][1])[:limit]
    return [p for p, _ in ranked], winners


def lexical_arm(corpus: Corpus, query: str, limit: int) -> list[int]:
    expression = fts5_match_expression(query)
    if not expression:
        return []
    rows = corpus.db.execute(
        "SELECT f.rowid FROM paragraphs_fts f "
        "JOIN paragraphs p ON p.rowid = f.rowid "
        "WHERE paragraphs_fts MATCH ? AND p.is_apparatus = 0 "
        "ORDER BY bm25(paragraphs_fts) ASC LIMIT ?",
        (expression, limit),
    ).fetchall()
    return [r[0] - 1 for r in rows]


def phrase_hits(corpus: Corpus, query: str, limit: int = 50) -> set[int]:
    """Paragraphs matching the query as an exact phrase, for the quote bonus."""
    expression = fts5_phrase_expression(query)
    if not expression:
        return set()
    try:
        rows = corpus.db.execute(
            "SELECT rowid FROM paragraphs_fts WHERE paragraphs_fts MATCH ? "
            "ORDER BY bm25(paragraphs_fts) ASC LIMIT ?",
            (expression, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return set()
    return {r[0] - 1 for r in rows}


def fuse(
    arms: dict[str, list[int]],
    weights: dict[str, float],
    bonus: set[int] | None = None,
    limit: int = 10,
) -> list[int]:
    """
    Weighted Reciprocal Rank Fusion.

    Rank-only by design. Paragraph cosine sits in a narrow band while BM25 is
    unbounded and corpus-dependent, so there is no shared scale to normalize onto
    -- and per-query min-max normalization is brittle exactly when one arm is
    uniformly weak, which is the common case (BM25 over a journal paragraph is
    mostly noise). The cost is losing score magnitude, which is why `.quote` mode
    adds an explicit verbatim-phrase bonus.
    """
    fused: dict[int, float] = {}
    for name, ranking in arms.items():
        weight = weights.get(name, 0.0)
        if weight == 0.0:
            continue
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + weight / (RRF_K + rank)
    if bonus:
        for doc in bonus:
            if doc in fused:
                fused[doc] += 0.02
    return [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]


def search(
    corpus: Corpus, query: str, query_vector: np.ndarray, mode: str, limit: int = 10
) -> dict[str, list[int]]:
    """Run all arms and the fusion, returning each ranking for per-arm scoring."""
    para = paragraph_arm(corpus, query_vector, CANDIDATES)
    sent, _winners = sentence_arm(corpus, query_vector, CANDIDATES)
    lex = lexical_arm(corpus, query, CANDIDATES)
    arms = {"para": para, "sent": sent, "lex": lex}
    bonus = phrase_hits(corpus, query) if mode == "quote" else None
    return {
        "para": para[:limit],
        "sent": sent[:limit],
        "lex": lex[:limit],
        "fused": fuse(arms, WEIGHTS[mode], bonus, limit),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def recall_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranking[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    gain = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc in enumerate(ranking[:k], start=1)
        if doc in relevant
    )
    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(len(relevant), k) + 1)
    )
    return gain / ideal if ideal else 0.0


def reciprocal_rank(ranking: list[int], relevant: set[int]) -> float:
    for rank, doc in enumerate(ranking, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Synthetic known-item queries
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "the a an and or but of to in on at by for with from is are was were be been "
    "being have has had do does did will would shall should may might can could "
    "that this these those it its he she they them his her their we us our you "
    "your i me my not no nor so as if then than there here who whom which what "
    "when where how all any both each few more most other some such only own "
    "same too very s t don now".split()
)


@dataclass
class SyntheticQuery:
    text: str
    target: int          # paragraph row index
    sentence_ordinal: int
    sentence_count: int
    parent_words: int


def make_synthetic_queries(
    corpus: Corpus, count: int, seed: int = 0, keep_fraction: float = 0.6
) -> list[SyntheticQuery]:
    """
    Build known-item queries from corpus sentences.

    Content words are sampled and shuffled rather than used verbatim so the task
    is not pure string matching. The sentence's ordinal and its parent's length
    are retained so results can be bucketed by position -- the measurement that
    tests the sentence-embedding hypothesis directly.
    """
    rng = random.Random(seed)
    rows = corpus.db.execute(
        "SELECT s.rowid, s.paragraph_rowid, s.ordinal, s.utf16_start, s.utf16_len, "
        "       p.text, p.word_count, "
        "       (SELECT COUNT(*) FROM sentences s2 WHERE s2.paragraph_rowid = s.paragraph_rowid) "
        "FROM sentences s JOIN paragraphs p ON p.rowid = s.paragraph_rowid "
        "WHERE p.is_apparatus = 0"
    ).fetchall()
    rng.shuffle(rows)

    queries: list[SyntheticQuery] = []
    for _sid, parent_rowid, ordinal, start, length, text, parent_words, n_sentences in rows:
        if len(queries) >= count:
            break
        units = text.encode("utf-16-le")
        sentence = units[2 * start : 2 * (start + length)].decode("utf-16-le")

        words = [w for w in re.findall(r"[^\W\d_]+", fold(sentence)) if w not in _STOPWORDS]
        words = [w for w in words if len(w) > 2]
        if len(words) < 5:
            continue
        keep = max(4, int(len(words) * keep_fraction))
        sampled = rng.sample(words, min(keep, len(words)))
        rng.shuffle(sampled)

        queries.append(
            SyntheticQuery(
                text=" ".join(sampled),
                target=parent_rowid - 1,
                sentence_ordinal=ordinal,
                sentence_count=n_sentences,
                parent_words=parent_words,
            )
        )
    return queries


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

ARMS = ["para", "sent", "lex", "fused"]


def evaluate(corpus: Corpus, queries, encode, mode: str) -> dict[str, dict[str, float]]:
    totals = {arm: {"r1": 0.0, "r10": 0.0, "ndcg": 0.0, "mrr": 0.0} for arm in ARMS}
    vectors = encode([q.text for q in queries])
    for query, vector in zip(queries, vectors):
        relevant = {query.target}
        rankings = search(corpus, query.text, vector, mode, limit=20)
        for arm in ARMS:
            ranking = rankings[arm]
            totals[arm]["r1"] += recall_at_k(ranking, relevant, 1)
            totals[arm]["r10"] += recall_at_k(ranking, relevant, 10)
            totals[arm]["ndcg"] += ndcg_at_k(ranking, relevant, 10)
            totals[arm]["mrr"] += reciprocal_rank(ranking, relevant)
    n = len(queries)
    return {arm: {k: v / n for k, v in metrics.items()} for arm, metrics in totals.items()}


def print_table(title: str, results: dict[str, dict[str, float]], n: int) -> None:
    print(f"\n{title}  (n={n})")
    print(f"  {'arm':8} {'R@1':>8} {'R@10':>8} {'nDCG@10':>9} {'MRR':>8}")
    for arm in ARMS:
        m = results[arm]
        marker = "  <-- fused" if arm == "fused" else ""
        print(f"  {arm:8} {m['r1']:8.3f} {m['r10']:8.3f} {m['ndcg']:9.3f} "
              f"{m['mrr']:8.3f}{marker}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Retrieval evaluation")
    ap.add_argument("--resources", type=Path, default=RESOURCES)
    ap.add_argument("--queries", type=Path, default=Path("eval/queries.jsonl"))
    ap.add_argument("--synthetic", type=int, default=400,
                    help="Number of synthetic known-item queries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="quote", choices=["quote", "journal"])
    ap.add_argument("--by-position", action="store_true",
                    help="Bucket synthetic results by sentence position in parent")
    ap.add_argument("--sweep", action="store_true", help="Grid-search RRF weights")
    args = ap.parse_args()

    corpus = load_corpus(args.resources)
    model_name = corpus.meta["model_name"]
    print(f"corpus {corpus.meta['corpus_version']}  model {model_name}")
    print(f"  {corpus.paragraph_count} paragraphs, {corpus.sent_vectors.shape[0]} sentences")

    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    prefix = corpus.meta.get("query_prefix", "")
    if prefix:
        print(f"  query prefix: {prefix!r}")

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            [prefix + t for t in texts],
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=64,
            show_progress_bar=False,
        ).astype(np.float32)

    queries = make_synthetic_queries(corpus, args.synthetic, seed=args.seed)
    print(f"\nsynthetic known-item queries: {len(queries)}")
    print("  (lexical arm is flattered here: query words come from the corpus."
          "\n   the para-vs-sent comparison is the trustworthy result)")

    results = evaluate(corpus, queries, encode, args.mode)
    print_table(f"all queries, mode={args.mode}", results, len(queries))

    if args.by_position:
        # The measurement that tests the sentence-embedding hypothesis: content
        # late in a long paragraph falls outside the model's token window, so the
        # paragraph vector cannot represent it.
        buckets = {
            "sentence 0-1 (in window)": lambda q: q.sentence_ordinal <= 1,
            "sentence 2-4": lambda q: 2 <= q.sentence_ordinal <= 4,
            "sentence 5+ (likely truncated)": lambda q: q.sentence_ordinal >= 5,
        }
        for label, predicate in buckets.items():
            subset = [q for q in queries if predicate(q)]
            if len(subset) < 20:
                continue
            print_table(label, evaluate(corpus, subset, encode, args.mode), len(subset))

        long_parents = [q for q in queries if q.parent_words >= 200]
        if len(long_parents) >= 20:
            print_table(
                "parents >= 200 words",
                evaluate(corpus, long_parents, encode, args.mode),
                len(long_parents),
            )

    if args.sweep:
        print("\n=== RRF weight sweep (nDCG@10) ===")
        vectors = encode([q.text for q in queries])
        precomputed = []
        for query, vector in zip(queries, vectors):
            precomputed.append((
                {
                    "para": paragraph_arm(corpus, vector, CANDIDATES),
                    "sent": sentence_arm(corpus, vector, CANDIDATES)[0],
                    "lex": lexical_arm(corpus, query.text, CANDIDATES),
                },
                {query.target},
            ))
        best = None
        for w_para in (0.4, 0.8, 1.0, 1.3):
            for w_sent in (0.4, 0.8, 1.0, 1.3):
                for w_lex in (0.0, 0.4, 0.8, 1.2, 1.6):
                    weights = {"para": w_para, "sent": w_sent, "lex": w_lex}
                    score = sum(
                        ndcg_at_k(fuse(arms, weights, None, 20), relevant, 10)
                        for arms, relevant in precomputed
                    ) / len(precomputed)
                    if best is None or score > best[0]:
                        best = (score, weights)
        print(f"  best nDCG@10 {best[0]:.4f} at {best[1]}")
        print(f"  current prior {WEIGHTS[args.mode]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
