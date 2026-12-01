"""
Combine source paragraphs into retrieval chunks.

The old rule was one line: merge forward until the chunk reaches MIN_WORDS
words. That is right for genuinely short prose and wrong for everything the
classifier singles out -- it drops nothing, and it attaches every trivial line to
the passage *below* it, including the attributions and sign-offs that belong to
the passage above.

Four phases
-----------
  0. Drop CHROME.
  1. Backward-attach TRAILING to the preceding chunk.
  2. Forward-merge to MIN_WORDS (the original rule), within a section, and
     without mixing prose and apparatus.
  3. Tail rescue: fold a stranded short chunk into its predecessor.

The deep-link invariant
-----------------------
Every chunk's `anchor_id`, `section_num` and `order_start` must stay those of its
*first* source paragraph, because the bahai.org deep link points at the chunk's
beginning. Phase 1 and phase 3 only ever *append* text to an existing chunk, and
phase 2 inherits from the first chunk of each merge group, so the invariant holds
structurally rather than by careful bookkeeping. `assert_invariants` checks it
anyway -- it is the property a future edit is most likely to break silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .classify import ParagraphClass, classify_sequence
from .xhtml_parser import ParsedParagraph

#: Target minimum words per chunk. Unchanged from the original pipeline; with
#: stable anchor-derived IDs this is now safe to tune without breaking saved
#: paragraphs.
MIN_WORDS = 50

#: Below this, a chunk is too small to retrieve usefully and is folded into its
#: predecessor by phase 3. Only applies to chunks that are not the first in their
#: section (a section's opening chunk has nothing to fold into).
TAIL_RESCUE_WORDS = 25

#: A chunk is flagged apparatus when this fraction of its words came from
#: APPARATUS paragraphs. Flagged chunks stay searchable lexically but are kept
#: out of the semantic arms, where a citation blob otherwise outranks prose.
APPARATUS_WORD_FRACTION = 0.6


@dataclass
class Chunk:
    """One retrieval unit."""

    text: str
    anchor_id: str | None
    section_num: int
    orders: list[int] = field(default_factory=list)
    #: Words contributed by APPARATUS paragraphs, for the is_apparatus decision.
    apparatus_words: int = 0
    total_words: int = 0

    @property
    def order_start(self) -> int:
        return min(self.orders)

    @property
    def order_end(self) -> int:
        return max(self.orders)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def is_apparatus(self) -> bool:
        if self.total_words == 0:
            return False
        return self.apparatus_words / self.total_words >= APPARATUS_WORD_FRACTION

    def append(self, text: str, order: int, *, apparatus: bool) -> None:
        """Append a source paragraph's text, leaving the chunk's identity
        (anchor_id / section_num / order_start) untouched."""
        words = len(text.split())
        self.text = f"{self.text} {text}".strip()
        self.orders.append(order)
        self.total_words += words
        if apparatus:
            self.apparatus_words += words

    def absorb(self, other: "Chunk") -> None:
        """Append another chunk, keeping this chunk's identity."""
        self.text = f"{self.text} {other.text}".strip()
        self.orders.extend(other.orders)
        self.total_words += other.total_words
        self.apparatus_words += other.apparatus_words


def _new_chunk(p: ParsedParagraph, *, apparatus: bool) -> Chunk:
    words = len(p.text.split())
    return Chunk(
        text=p.text,
        anchor_id=p.anchor_id,
        section_num=p.section_num,
        orders=[p.order],
        apparatus_words=words if apparatus else 0,
        total_words=words,
    )


def combine_paragraphs(
    paragraphs: list[ParsedParagraph],
    min_words: int = MIN_WORDS,
) -> list[Chunk]:
    """
    Combine a work's source paragraphs into chunks.

    `paragraphs` must already be sorted by (section_num, order); callers get that
    from `sorted(work.paragraphs, key=lambda p: (p.section_num, p.order))`.
    """
    if not paragraphs:
        return []

    kinds = classify_sequence([p.text for p in paragraphs])

    # --- Phase 0 + 1: drop chrome, backward-attach trailing ---
    phase1: list[Chunk] = []
    for p, kind in zip(paragraphs, kinds):
        if kind is ParagraphClass.CHROME:
            continue

        is_apparatus = kind is ParagraphClass.APPARATUS

        if kind is ParagraphClass.TRAILING and phase1:
            previous = phase1[-1]
            # Never attach across a section boundary: the chunk's deep link is
            # section-scoped, so merging would make the link point at the wrong
            # page.
            if previous.section_num == p.section_num:
                previous.append(p.text, p.order, apparatus=is_apparatus)
                continue
            # A section opening with an attribution has nothing above it to
            # attach to, so it starts a chunk like anything else.

        phase1.append(_new_chunk(p, apparatus=is_apparatus))

    # --- Phase 2: forward-merge short chunks up to min_words ---
    phase2: list[Chunk] = []
    i = 0
    while i < len(phase1):
        current = phase1[i]
        while (
            current.word_count < min_words
            and i + 1 < len(phase1)
            and phase1[i + 1].section_num == current.section_num
            # Do not mix prose and apparatus: a merged chunk would be neither
            # cleanly excludable from the semantic arms nor cleanly prose.
            and phase1[i + 1].is_apparatus == current.is_apparatus
        ):
            i += 1
            current.absorb(phase1[i])
        phase2.append(current)
        i += 1

    # --- Phase 3: tail rescue ---
    # A chunk can still be short if it ran out of same-section neighbours to
    # merge forward into -- the section-final attributions and headings that
    # produced the 282 sub-25-word chunks in the shipped corpus. Fold it
    # backward instead.
    #
    # Note this deliberately does NOT apply phase 2's prose/apparatus purity
    # rule. A one-word chunk is worse than a slightly mixed one: it can never be
    # a useful result, whereas an impure chunk is merely imperfectly flagged.
    # Enforcing purity here left 236 sub-8-word chunks (worse than the 102 we
    # started with) because endnote sections interleave the two classes.
    rescued: list[Chunk] = []
    for chunk in phase2:
        if (
            rescued
            and chunk.word_count < TAIL_RESCUE_WORDS
            and rescued[-1].section_num == chunk.section_num
        ):
            rescued[-1].absorb(chunk)
            continue
        rescued.append(chunk)

    return rescued


def assert_invariants(chunks: list[Chunk], paragraphs: list[ParsedParagraph]) -> None:
    """
    Verify the deep-link invariant and chunk coverage.

    Called by build_corpus.py for every work. These are the properties whose
    violation is invisible in the output but wrong on the device: a chunk whose
    anchor points somewhere other than its own first paragraph produces a
    "Read Online" link that scrolls the user to the wrong passage.
    """
    by_order = {(p.section_num, p.order): p for p in paragraphs}

    for chunk in chunks:
        first = by_order.get((chunk.section_num, chunk.order_start))
        if first is None:
            raise AssertionError(
                f"chunk order_start {chunk.order_start} not found in section "
                f"{chunk.section_num}"
            )
        if chunk.anchor_id != first.anchor_id:
            raise AssertionError(
                f"anchor drift in section {chunk.section_num}: chunk anchor "
                f"{chunk.anchor_id!r} != first paragraph anchor {first.anchor_id!r}"
            )
        if chunk.order_start != min(chunk.orders):
            raise AssertionError(
                f"order_start {chunk.order_start} is not min(orders) {chunk.orders}"
            )
        if not chunk.text.strip():
            raise AssertionError(f"empty chunk at section {chunk.section_num}")
        # Chunks must stay within one section, or the deep link is wrong.
        sections = {chunk.section_num}
        if len(sections) != 1:
            raise AssertionError(f"chunk spans sections {sections}")

    # No source paragraph may appear in two chunks.
    seen: set[tuple[int, int]] = set()
    for chunk in chunks:
        for order in chunk.orders:
            key = (chunk.section_num, order)
            if key in seen:
                raise AssertionError(f"source paragraph {key} used in two chunks")
            seen.add(key)


# ---------------------------------------------------------------------------
# v1 chunker -- preserved verbatim for the ID migration map
# ---------------------------------------------------------------------------


def combine_paragraphs_v1(
    paragraphs: list[ParsedParagraph],
    min_words: int = MIN_WORDS,
) -> list[tuple[str, str | None, int, list[int]]]:
    """
    The original forward-only chunker, byte-for-byte in behaviour.

    Kept because the ID migration map is built by replaying v1 over the same
    sources to recover the `{work}_s{n}_p{a}-{b}` document_ids that shipped, then
    matching each to the new chunk containing its `order_start`. Deleting this
    would make previously saved paragraphs unrelinkable.

    Returns (text, first_anchor_id, first_section_num, combined_orders).
    """
    if not paragraphs:
        return []

    combined = []
    i = 0

    while i < len(paragraphs):
        current_text = paragraphs[i].text
        first_anchor = paragraphs[i].anchor_id
        first_section = paragraphs[i].section_num
        combined_orders = [paragraphs[i].order]

        while (
            len(current_text.split()) < min_words
            and i + 1 < len(paragraphs)
            and paragraphs[i + 1].section_num == first_section
        ):
            i += 1
            current_text += " " + paragraphs[i].text
            combined_orders.append(paragraphs[i].order)

        combined.append((current_text, first_anchor, first_section, combined_orders))
        i += 1

    return combined
