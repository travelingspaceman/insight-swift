"""
Split chunks into sentences, with offsets back into the parent chunk.

Why sentences at all
--------------------
The embedding model has a fixed token window (128 in the shipped build, 512
after the model swap). Mean chunk length is ~129 words and the 90th percentile is
~226, so a large share of chunks are truncated: the stored paragraph vector
describes only the opening of the text. Embedding each sentence separately gives
full coverage, and lets a chunk that addresses several themes be retrieved by any
of them rather than by whatever its averaged opening happens to resemble.

Offsets, not text
-----------------
Sentence *text* is never stored -- the corpus database keeps only
`(paragraph_rowid, utf16_start, utf16_len)` and the app slices the parent chunk.
That saves ~20 MB and makes it impossible for sentence text to drift out of sync
with its parent.

Offsets are **UTF-16 code units**, not UTF-8 bytes or Python character indices.
Swift's `String.Index(utf16Offset:in:)` exists and `AttributedString` highlighting
wants UTF-16, while there is no clean UTF-8-offset initialiser. Python character
indices would also be wrong: this corpus is pure BMP so they happen to coincide
today, but a single astral character would desynchronise the two sides silently.
`utf16_offsets` converts explicitly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: A sentence shorter than this is merged into its neighbour rather than
#: embedded on its own. A 3-word fragment produces a near-meaningless vector that
#: still competes for top-k slots. Also absorbs the attribution tails that
#: phase 1 of the chunker appends ("... of God. --Baha'u'llah").
MIN_SENTENCE_WORDS = 5

#: Tokens that end in a period without ending a sentence. Checked against the
#: word preceding a candidate boundary.
ABBREVIATIONS = frozenset(
    {
        # titles
        "mr", "mrs", "ms", "dr", "st", "rev", "hon", "prof", "sir", "esq",
        "jr", "sr", "capt", "col", "gen", "lt", "sgt",
        # references
        "vol", "no", "nos", "p", "pp", "cf", "ca", "ed", "eds", "trans",
        "fig", "ch", "chap", "sec", "para", "n", "ff", "al", "v", "vs",
        "ibid", "op", "cit", "loc", "viz", "etc", "et",
        # latin / dated abbreviations
        "e.g", "i.e", "a.h", "a.d", "b.c", "c.e", "b.c.e",
        # corpus-specific
        "qur", "hadith", "mt", "lk", "jn",
        # months often abbreviated in datelines
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sept", "sep",
        "oct", "nov", "dec",
    }
)

#: A candidate boundary: sentence-final punctuation, optional closing quotes or
#: brackets, whitespace, then something that can open a sentence.
#:
#: Deliberately conservative -- it requires the next character to be an opening
#: quote/bracket or an uppercase letter (including the accented capitals used in
#: transliteration). Over-splitting is worse than under-splitting here: a
#: fragment yields a bad vector, whereas a slightly long sentence is still fine.
_BOUNDARY = re.compile(
    r"""
    (?<=[.!?…])        # sentence-final punctuation or ellipsis
    (?P<close>[\"'’”\)\]»]*)   # optional closing quotes/brackets
    \s+                     # at least one space
    (?=[\"'‘“\(\[]*[A-ZÁÍÚḤḌṢṬẒ‘’])
    """,
    re.VERBOSE,
)

#: The word immediately before a candidate boundary.
_PRECEDING_WORD = re.compile(r"([\w.’']+)[.!?…][\"'’”\)\]»]*\s*$")


@dataclass(frozen=True)
class Sentence:
    """One sentence, located within its parent chunk by UTF-16 offsets."""

    text: str
    utf16_start: int
    utf16_len: int
    ordinal: int


def utf16_length(text: str) -> int:
    """Length of `text` in UTF-16 code units, as Swift counts it."""
    return len(text.encode("utf-16-le")) // 2


def _is_false_boundary(text: str, position: int) -> bool:
    """
    True when a candidate boundary is inside an abbreviation or an initial.

    Two cases, both common in this corpus:
      - "vol. 2", "cf. Qur'an", "p. 71"  -> abbreviation list
      - "J. E. Esslemont"                -> single-letter initial
    """
    match = _PRECEDING_WORD.search(text[:position])
    if match is None:
        return False
    word = match.group(1).rstrip(".").lower()
    if not word:
        return False
    if word in ABBREVIATIONS:
        return True
    # A single letter before a period is an initial, not a sentence end.
    if len(word) == 1 and word.isalpha():
        return True
    return False


def split_sentences(text: str) -> list[Sentence]:
    """
    Split a chunk into sentences with UTF-16 offsets into `text`.

    Guarantees, asserted by `assert_offsets`:
      - slicing `text` by each sentence's offsets reproduces its `text` exactly
      - sentences appear in order and do not overlap
      - the gaps between them contain only whitespace (nothing is lost)
    """
    if not text.strip():
        return []

    # 1. Find candidate boundaries, rejecting abbreviations and initials.
    cuts: list[int] = []
    for match in _BOUNDARY.finditer(text):
        position = match.end("close")
        if not _is_false_boundary(text, position):
            cuts.append(position)

    # 2. Slice into spans of (start, end) character indices.
    spans: list[tuple[int, int]] = []
    start = 0
    for cut in cuts:
        if cut > start:
            spans.append((start, cut))
        start = cut
    if start < len(text):
        spans.append((start, len(text)))

    # 3. Merge spans that are too short to embed usefully.
    merged: list[tuple[int, int]] = []
    for span in spans:
        fragment = text[span[0] : span[1]].strip()
        if (
            merged
            and len(fragment.split()) < MIN_SENTENCE_WORDS
        ):
            # Extend the previous span to swallow this one, preserving coverage.
            merged[-1] = (merged[-1][0], span[1])
            continue
        merged.append(span)

    # A leading short span has no predecessor; fold it into its successor so the
    # first sentence is never a fragment.
    if len(merged) > 1:
        first = text[merged[0][0] : merged[0][1]].strip()
        if len(first.split()) < MIN_SENTENCE_WORDS:
            merged[1] = (merged[0][0], merged[1][1])
            merged.pop(0)

    # 4. Emit, trimming surrounding whitespace and converting to UTF-16 offsets.
    sentences: list[Sentence] = []
    for ordinal, (span_start, span_end) in enumerate(merged):
        raw = text[span_start:span_end]
        lead = len(raw) - len(raw.lstrip())
        trimmed = raw.strip()
        if not trimmed:
            continue
        char_start = span_start + lead
        sentences.append(
            Sentence(
                text=trimmed,
                utf16_start=utf16_length(text[:char_start]),
                utf16_len=utf16_length(trimmed),
                ordinal=ordinal,
            )
        )

    # Re-number after any skips so ordinals stay contiguous.
    return [
        Sentence(s.text, s.utf16_start, s.utf16_len, i)
        for i, s in enumerate(sentences)
    ]


def assert_offsets(text: str, sentences: list[Sentence]) -> None:
    """
    Verify every sentence's offsets round-trip, and that nothing but whitespace
    falls between sentences.

    Called by build_corpus.py for every chunk. A wrong offset is invisible in the
    data but highlights the wrong words on screen, so this is checked rather than
    trusted.
    """
    units = text.encode("utf-16-le")

    previous_end = 0
    for sentence in sentences:
        start = sentence.utf16_start
        end = start + sentence.utf16_len

        sliced = units[2 * start : 2 * end].decode("utf-16-le")
        if sliced != sentence.text:
            raise AssertionError(
                f"offset round-trip failed at ordinal {sentence.ordinal}:\n"
                f"  expected {sentence.text[:80]!r}\n"
                f"  sliced   {sliced[:80]!r}"
            )

        if start < previous_end:
            raise AssertionError(
                f"sentence {sentence.ordinal} overlaps the previous one "
                f"({start} < {previous_end})"
            )

        gap = units[2 * previous_end : 2 * start].decode("utf-16-le")
        if gap.strip():
            raise AssertionError(
                f"non-whitespace dropped before ordinal {sentence.ordinal}: {gap!r}"
            )
        previous_end = end

    tail = units[2 * previous_end :].decode("utf-16-le")
    if tail.strip():
        raise AssertionError(f"non-whitespace dropped after last sentence: {tail!r}")
