"""
Canonical text folding for the Insight corpus.

ONE fold function, three consumers:
  1. FTS5 index content  (`text_fold` column in corpus.sqlite3)
  2. Search query folding (Swift `TextNormalizer`, generated from this table)
  3. Embedding input      (replaces generate_embeddings.normalize_for_embedding)

Why an explicit table instead of NFKD + combining-strip
-------------------------------------------------------
The previous pipeline folded with `unicodedata.normalize("NFKD", s)` plus a
combining-character filter, which Swift cannot reproduce character-for-character
(`CharacterSet.nonBaseCharacters` is not the same set as Python's
`unicodedata.combining(c) != 0`). The Swift side therefore only lowercased, and
corpus and query text were normalized differently -- a silent train/serve skew.

The corpus contains exactly 55 distinct non-ASCII scalars (verified over all
22,133 chunks of paragraphs.json). Every one is handled below, so this table is
*complete*, and `fold()` output is guaranteed **pure ASCII**. That property is
what makes Python/Swift parity structural rather than aspirational: once both
sides agree on this table, there is no residual Unicode behaviour to diverge on.
`assert_pure_ascii` enforces it at build time.

Why joiners are DELETED rather than treated as separators
---------------------------------------------------------
SQLite's `unicode61` tokenizer treats U+2019 as a token *separator*. Indexing raw
text means "Baha'u'llah" becomes three tokens (baha / u / llah), and a user
typing "bahaullah" gets ZERO lexical hits -- `remove_diacritics 2` does not help,
because the problem is segmentation, not accents. Deleting apostrophes and
hyphens instead collapses every spelling to a single token:

    Baha'u'llah  (U+2019)  ->  bahaullah
    Baha'u'llah  (U+0027)  ->  bahaullah
    Bahaullah              ->  bahaullah
    'Abdu'l-Baha (U+2011)  ->  abdulbaha
    'Abdu'l-Baha (U+002D)  ->  abdulbaha
    Kitab-i-Iqan           ->  kitabiiqan

Known limitation: the space-separated spelling ("Kitab i Iqan") folds to three
tokens and will not match the joined form lexically. The semantic arms cover that
case. Quantified by eval/run_eval.py rather than guessed at.
"""

from __future__ import annotations

import re
import unicodedata

# Bump when the table or algorithm changes. Stored in corpus_meta.normalizer_version
# and checked by the Swift side at startup -- a mismatch means the FTS index was
# built with a different fold than the one folding queries, which degrades
# silently rather than failing, so it must be asserted.
NORMALIZER_VERSION = 1

# ---------------------------------------------------------------------------
# The complete inventory of non-ASCII scalars in the corpus, partitioned.
# Counts are occurrences across paragraphs.json, recorded so that an unexpected
# change in the source HTML shows up as a diff here.
# ---------------------------------------------------------------------------

#: Accented Latin -> unaccented base letter. Covers the Baha'i transliteration
#: scheme (acute accents and underdots) plus incidental European names.
FOLD_MAP: dict[str, str] = {
    # acute accent (transliteration of long vowels)
    "á": "a",  # á  36631
    "Á": "A",  # Á    870
    "í": "i",  # í  11630
    "Í": "I",  # Í    344
    "ú": "u",  # ú   1392
    "Ú": "U",  # Ú     41
    "é": "e",  # é    135
    # underdot (transliteration of emphatic consonants)
    "ḥ": "h",  # ḥ   1617
    "Ḥ": "H",  # Ḥ   1266
    "ḍ": "d",  # ḍ    663
    "Ḍ": "D",  # Ḍ     32
    "ṣ": "s",  # ṣ    348
    "Ṣ": "S",  # Ṣ    166
    "ṭ": "t",  # ṭ    301
    "Ṭ": "T",  # Ṭ    483
    "ẓ": "z",  # ẓ    159
    "Ẓ": "Z",  # Ẓ     14
    # incidental European diacritics (proper names, loanwords)
    "è": "e",  # è     26
    "ë": "e",  # ë     23
    "ê": "e",  # ê      7
    "à": "a",  # à     21
    "â": "a",  # â      7
    "ã": "a",  # ã      3
    "ô": "o",  # ô     14
    "ö": "o",  # ö     12
    "ò": "o",  # ò      3
    "ï": "i",  # ï      4
    "î": "i",  # î      1
    "ü": "u",  # ü      3
    "û": "u",  # û      1
    "ù": "u",  # ù      1
    "ç": "c",  # ç      5
    "ñ": "n",  # ñ      1
    "ş": "s",  # ş      1
    # numeric forms
    "²": "2",    # ²    1
    "½": "1/2",  # ½    1
}

#: Deleted outright. Two groups, both of which must vanish rather than become
#: separators, or the token-splitting bug described in the module docstring
#: reappears:
#:   - intra-word joiners (apostrophes, hyphens)
#:   - zero-width format controls and stray combining marks
DELETE_SET: frozenset[str] = frozenset(
    {
        # apostrophes -- the 'ayn/hamza in transliteration
        "’",  # ’  32774  RIGHT SINGLE QUOTATION MARK
        "‘",  # ‘   5394  LEFT SINGLE QUOTATION MARK
        "'",  # '         APOSTROPHE (ASCII)
        # hyphens -- compound transliterations (Kitab-i-Iqan) and compound words
        "‑",  # ‑   1773  NON-BREAKING HYPHEN
        "-",  # -         HYPHEN-MINUS (ASCII)
        # zero-width format controls
        "⁠",  #      7  WORD JOINER
        "‎",  #      2  LEFT-TO-RIGHT MARK
        # stray combining marks (digraph underlines in transliteration)
        "͟",  #     28  COMBINING DOUBLE MACRON BELOW
        "́",  #      2  COMBINING ACUTE ACCENT
        "̲",  #      1  COMBINING LOW LINE
    }
)

#: Mapped to a space: genuine word separators and decorative symbols. Folding
#: these to space rather than deleting them keeps "peace—war" from becoming the
#: single token "peacewar".
SPACE_SET: frozenset[str] = frozenset(
    {
        "“",  # “  11734  LEFT DOUBLE QUOTATION MARK
        "”",  # ”  11568  RIGHT DOUBLE QUOTATION MARK
        "—",  # —   5717  EM DASH
        "–",  # –    707  EN DASH
        "…",  # …   1860  HORIZONTAL ELLIPSIS
        "»",  # »    433  RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK
        "©",  # ©    667  COPYRIGHT SIGN
        "¶",  # ¶    219  PILCROW SIGN
        "•",  # •      5  BULLET
        "£",  # £      5  POUND SIGN
        "°",  # °      1  DEGREE SIGN
    }
)

_WHITESPACE_RE = re.compile(r"\s+")

#: Single translation table consumed by `str.translate`, so folding is one
#: C-level pass rather than a Python per-character loop. `fold` runs over the
#: whole corpus (41k paragraphs plus ~100k sentences) on every build and on every
#: query, so this matters: the loop version took tens of seconds per corpus pass.
#: Semantics are identical -- None deletes, a string substitutes.
_TRANSLATION: dict[int, str | None] = {
    **{ord(ch): None for ch in DELETE_SET},
    **{ord(ch): " " for ch in SPACE_SET},
    **{ord(ch): repl for ch, repl in FOLD_MAP.items()},
}


def fold(text: str) -> str:
    """
    Fold text to the canonical lowercase-ASCII form used for FTS indexing,
    query matching, and embedding input.

    Steps, in order (the Swift implementation must match exactly):
      1. NFC normalize   -- collapse decomposed sequences to precomposed form, so
                            a decomposed "a" + U+0301 is handled by FOLD_MAP
                            rather than falling through to the delete set.
      2. Per-scalar map  -- DELETE_SET, SPACE_SET, FOLD_MAP, else keep.
      3. Lowercase       -- safe and locale-independent because the string is
                            pure ASCII by this point.
      4. Collapse runs of whitespace; strip.
    """
    folded = unicodedata.normalize("NFC", text).translate(_TRANSLATION).lower()
    return _WHITESPACE_RE.sub(" ", folded).strip()


def assert_pure_ascii(folded: str, source: str) -> None:
    """
    Guard the invariant that makes Swift parity structural.

    Any non-ASCII scalar surviving `fold` is a scalar missing from the table --
    i.e. new source HTML introduced a character this module has never seen. That
    must fail the build loudly, because the alternative is Swift and Python
    disagreeing on it silently.
    """
    stray = {ch for ch in folded if ord(ch) > 127}
    if stray:
        detail = ", ".join(
            f"U+{ord(ch):04X} ({unicodedata.name(ch, '<unnamed>')})"
            for ch in sorted(stray)
        )
        raise ValueError(
            f"fold() left non-ASCII scalars: {detail}\n"
            f"Add them to FOLD_MAP, DELETE_SET, or SPACE_SET in scraper/normalize.py "
            f"and bump NORMALIZER_VERSION.\n"
            f"Source text: {source[:200]!r}"
        )


# ---------------------------------------------------------------------------
# FTS5 query construction
# ---------------------------------------------------------------------------

#: FTS5 MATCH tokens must be double-quoted. Unquoted user input containing
#: NOT / OR / NEAR / ^ / : / - makes sqlite3_prepare_v3 *fail* rather than
#: degrade, so quoting is the syntax guard, not a nicety. Swift's
#: CorpusDatabase.bm25Search mirrors this exactly.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def query_tokens(query: str) -> list[str]:
    """Fold a query and split it into FTS5-safe bare tokens."""
    return _TOKEN_RE.findall(fold(query))


def fts5_match_expression(query: str, prefix_last: bool = True) -> str:
    """
    Build an OR-of-terms FTS5 MATCH expression from raw user input.

    `prefix_last` appends `*` to the final token for as-you-type behaviour,
    backed by the index's `prefix='2 3 4'` setting.

    Returns "" when the query folds to nothing, which callers must treat as
    "skip the lexical arm" rather than passing an empty MATCH to SQLite.
    """
    tokens = query_tokens(query)
    if not tokens:
        return ""

    terms = [f'"{t}"' for t in tokens[:-1]]
    last = tokens[-1]
    terms.append(f'"{last}"*' if prefix_last else f'"{last}"')
    return " OR ".join(terms)


def fts5_phrase_expression(query: str) -> str:
    """
    Build an exact-phrase MATCH expression, used by `.quote` mode to award a
    verbatim-match bonus. Returns "" for queries of fewer than two tokens, where
    a "phrase" is meaningless and would just duplicate the OR query.
    """
    tokens = query_tokens(query)
    if len(tokens) < 2:
        return ""
    return '"' + " ".join(tokens) + '"'


# ---------------------------------------------------------------------------
# Swift code generation
# ---------------------------------------------------------------------------

_SWIFT_HEADER = """\
// Generated by scraper/normalize.py -- DO NOT EDIT BY HAND.
//
// Mirrors the canonical fold in scraper/normalize.py. The corpus contains
// exactly 55 distinct non-ASCII scalars, all handled here, so `fold` always
// returns pure ASCII. Parity with Python is enforced by
// TextNormalizerParityTests against eval/fold_golden.json.
//
// Regenerate with:  python -m scraper.normalize --emit-swift

import Foundation

public struct TextNormalizer: Sendable {
    public static let version = %d

    public init() {}
"""

_SWIFT_FOOTER = """
    /// Fold text to canonical lowercase ASCII for FTS matching and embedding input.
    ///
    /// Must stay step-for-step identical to `fold()` in scraper/normalize.py:
    /// NFC -> per-scalar map -> lowercase -> collapse whitespace -> trim.
    public func fold(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        out.reserveCapacity(text.unicodeScalars.count)

        // `precomposedStringWithCanonicalMapping` is NFC, matching Python's
        // unicodedata.normalize("NFC", ...).
        for scalar in text.precomposedStringWithCanonicalMapping.unicodeScalars {
            if Self.deleteSet.contains(scalar) { continue }
            if Self.spaceSet.contains(scalar) { out.append(" "); continue }
            if let mapped = Self.foldMap[scalar] {
                out.append(contentsOf: mapped.unicodeScalars)
            } else {
                out.append(scalar)
            }
        }

        // Safe and locale-independent: the string is pure ASCII by this point.
        let lowered = String(out).lowercased()

        // Collapse whitespace runs and trim, matching Python's re.sub(r"\\s+", " ").
        var result = ""
        result.reserveCapacity(lowered.count)
        var pendingSpace = false
        for ch in lowered.unicodeScalars {
            if Self.isWhitespace(ch) {
                if !result.isEmpty { pendingSpace = true }
                continue
            }
            if pendingSpace { result.append(" "); pendingSpace = false }
            result.unicodeScalars.append(ch)
        }
        return result
    }

    /// Matches Python's `\\s` over the scalars that survive folding.
    private static func isWhitespace(_ s: Unicode.Scalar) -> Bool {
        switch s.value {
        case 0x20, 0x09, 0x0A, 0x0B, 0x0C, 0x0D: return true
        default: return false
        }
    }

    /// Fold a query into bare FTS5 tokens (`[a-z0-9]+` runs of the folded form).
    ///
    /// Mirrors `query_tokens` in scraper/normalize.py, whose regex is
    /// `[a-z0-9]+` over the folded string. Because `fold` returns pure ASCII,
    /// testing `isLetter || isNumber` on the folded output is equivalent.
    public func queryTokens(_ query: String) -> [String] {
        fold(query)
            .split(whereSeparator: { !($0.isLetter || $0.isNumber) })
            .map(String.init)
            .filter { !$0.isEmpty }
    }

    /// Build an OR-of-terms FTS5 MATCH expression from raw user input.
    ///
    /// Every token is wrapped in double quotes. That is a correctness
    /// requirement, not tidiness: unquoted input containing `NOT`, `OR`, `NEAR`,
    /// `^`, `:` or `-` makes `sqlite3_prepare_v3` *fail* rather than degrade, so
    /// a user typing "faith NOT fear" would get an error instead of results.
    ///
    /// The final token gets a `*` prefix operator for as-you-type matching,
    /// backed by the index's `prefix='2 3 4'` setting.
    ///
    /// Returns "" when the query folds to nothing. Callers must treat that as
    /// "skip the lexical arm" -- an empty MATCH is an error in SQLite.
    public func matchExpression(_ query: String, prefixLast: Bool = true) -> String {
        let tokens = queryTokens(query)
        guard !tokens.isEmpty else { return "" }
        var terms = tokens.dropLast().map { "\\"\\($0)\\"" }
        let last = tokens[tokens.count - 1]
        terms.append(prefixLast ? "\\"\\(last)\\"*" : "\\"\\(last)\\"")
        return terms.joined(separator: " OR ")
    }

    /// Build an exact-phrase MATCH expression, used for the `.quote` verbatim
    /// bonus. Empty for fewer than two tokens, where a phrase would just
    /// duplicate the OR query.
    public func phraseExpression(_ query: String) -> String {
        let tokens = queryTokens(query)
        guard tokens.count >= 2 else { return "" }
        return "\\"" + tokens.joined(separator: " ") + "\\""
    }
}
"""


def emit_swift() -> str:
    """Generate Services/Corpus/TextNormalizer.swift from the tables above."""
    lines = [_SWIFT_HEADER % NORMALIZER_VERSION]

    def scalar_literal(ch: str) -> str:
        return f'Unicode.Scalar({hex(ord(ch))})!'

    lines.append("    static let foldMap: [Unicode.Scalar: String] = [")
    for ch, repl in FOLD_MAP.items():
        name = unicodedata.name(ch, "<unnamed>")
        lines.append(f'        {scalar_literal(ch)}: "{repl}",  // {name}')
    lines.append("    ]\n")

    lines.append("    static let deleteSet: Set<Unicode.Scalar> = [")
    for ch in sorted(DELETE_SET, key=ord):
        name = unicodedata.name(ch, "<unnamed>")
        lines.append(f"        {scalar_literal(ch)},  // {name}")
    lines.append("    ]\n")

    lines.append("    static let spaceSet: Set<Unicode.Scalar> = [")
    for ch in sorted(SPACE_SET, key=ord):
        name = unicodedata.name(ch, "<unnamed>")
        lines.append(f"        {scalar_literal(ch)},  // {name}")
    lines.append("    ]")

    lines.append(_SWIFT_FOOTER)
    return "\n".join(lines)


def main() -> int:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Canonical corpus text fold")
    ap.add_argument("--emit-swift", type=Path, nargs="?",
                    const=Path("InsightApp/Sources/InsightApp/Services/Corpus/TextNormalizer.swift"),
                    help="Write the generated Swift TextNormalizer")
    ap.add_argument("--emit-golden", type=Path, nargs="?",
                    const=Path("eval/fold_golden.json"),
                    help="Write parity fixtures sampled from paragraphs.json")
    ap.add_argument("--paragraphs", type=Path, default=Path("paragraphs.json"))
    ap.add_argument("--golden-count", type=int, default=1000)
    ap.add_argument("--verify", action="store_true",
                    help="Fold every chunk and assert pure-ASCII output")
    args = ap.parse_args()

    if args.emit_swift:
        args.emit_swift.parent.mkdir(parents=True, exist_ok=True)
        args.emit_swift.write_text(emit_swift(), encoding="utf-8")
        print(f"wrote {args.emit_swift}")

    if args.verify or args.emit_golden:
        paragraphs = json.loads(args.paragraphs.read_text(encoding="utf-8"))
        for p in paragraphs:
            assert_pure_ascii(fold(p["text"]), p["text"])
        print(f"verified: fold() is pure ASCII over all {len(paragraphs)} chunks")

    if args.emit_golden:
        paragraphs = json.loads(args.paragraphs.read_text(encoding="utf-8"))
        # Deterministic stride sample -- no RNG, so the golden file is stable
        # across runs and diffs cleanly.
        stride = max(1, len(paragraphs) // args.golden_count)
        cases = []
        for p in paragraphs[::stride][: args.golden_count]:
            # Prefix rather than whole chunk: keeps the fixture small while still
            # covering the accented/apostrophe-dense opening of each chunk.
            raw = p["text"][:300]
            cases.append({"raw": raw, "folded": fold(raw)})
        # Hand-written edge cases that the stride sample may miss.
        for raw in [
            "Bahá’u’lláh",
            "Baha'u'llah",
            "Bahaullah",
            "‘Abdu’l‑Bahá",
            "'Abdu'l-Baha",
            "Kitáb-i-Íqán",
            "The Universal House of Justice",
            "Shoghi Effendi—“Guardian”",
            "Ḥusayn Ṣáḍiq Ṭáhirih Ẓuhúr",
            "peace—war",
            "½ ² © 2026",
            "",
            "   ",
        ]:
            cases.append({"raw": raw, "folded": fold(raw)})
        args.emit_golden.parent.mkdir(parents=True, exist_ok=True)
        args.emit_golden.write_text(
            json.dumps(
                {"normalizer_version": NORMALIZER_VERSION, "cases": cases},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {args.emit_golden} ({len(cases)} cases)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
