"""
Stable document IDs, and the old -> new migration map.

The problem with the shipped scheme
-----------------------------------
`document_id` was `f"{work_id}_s{section}_p{order_start}[-{order_end}]"`, where
the orders are DOM indices of the chunk's constituent paragraphs. Those indices
move whenever the chunker changes, so IDs churned for essentially every record
between shipped corpora:

    11,338 records   "19851001_001_para_0-7"          (docx era)
    16,576 records   "tablet-auguste-forel_s1_p0-7"
    22,133 records   "tablet-auguste-forel_s1_p1-4"   <- same passage, new id

`SavedParagraph.documentId` is the only link from a user's saved item to the
corpus, so each of those changes silently orphaned every save.

The new scheme
--------------
    {work_id}:s{section_num}:a{anchor_id}            when an anchor exists (93.5%)
    {work_id}:s{section_num}:h{sha1(fold(text))[:12]}   otherwise

`anchor_id` is bahai.org's own citable anchor for the paragraph, so it is stable
across re-scrapes and independent of our chunking. Verified over the shipped
corpus: `(work_id, section_num, anchor_id)` has zero collisions across the 20,703
anchored records.

What this does and does not buy
-------------------------------
Re-chunking that changes where a chunk *ends* no longer changes its ID, because
the ID derives from the chunk's *start* anchor. Tuning MIN_WORDS is therefore
free from here on.

What is not free is this very change: backward-attaching a trivial paragraph that
currently *starts* a chunk necessarily destroys that chunk's identity. So the
migration map is load-bearing for this release, not a safety net -- hence
`build_migration_map` and its resolution floor.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from .chunker import Chunk, combine_paragraphs_v1
from .normalize import fold
from .xhtml_parser import ParsedParagraph

#: Characters of the text hash kept for the fallback ID. 12 hex chars = 48 bits;
#: over ~1,400 fallback records the collision probability is negligible, and
#: `assign_ids` appends an ordinal if one occurs anyway.
_HASH_CHARS = 12

#: Minimum fraction of old IDs that must resolve to a new ID (or be explained as
#: dropped chrome) for the build to proceed. Below this, something structural
#: changed and shipping would orphan saved paragraphs.
MIN_RESOLUTION = 0.98


def document_id(work_id: str, chunk: Chunk) -> str:
    """Build the stable document ID for a chunk."""
    if chunk.anchor_id:
        return f"{work_id}:s{chunk.section_num}:a{chunk.anchor_id}"
    digest = hashlib.sha1(fold(chunk.text).encode("utf-8")).hexdigest()[:_HASH_CHARS]
    return f"{work_id}:s{chunk.section_num}:h{digest}"


def assign_ids(work_id: str, chunks: list[Chunk]) -> list[tuple[str, Chunk]]:
    """
    Assign IDs to a work's chunks, disambiguating any collision.

    A collision should not happen -- it would mean two chunks in the same section
    share an anchor, or two anchorless chunks have identical folded text -- but
    appending an ordinal is cheaper than a failed build, and the duplicate is
    reported by `build_corpus.py`.
    """
    seen: dict[str, int] = defaultdict(int)
    out: list[tuple[str, Chunk]] = []
    for chunk in chunks:
        base = document_id(work_id, chunk)
        seen[base] += 1
        identifier = base if seen[base] == 1 else f"{base}:{seen[base] - 1}"
        out.append((identifier, chunk))
    return out


def v1_document_id(work_id: str, section_num: int, orders: list[int]) -> str:
    """Reproduce the shipped ID for a v1 chunk, so old saves can be matched."""
    if len(orders) == 1:
        return f"{work_id}_s{section_num}_p{orders[0]}"
    return f"{work_id}_s{section_num}_p{orders[0]}-{orders[-1]}"


#: The shipped pipeline's entire boilerplate filter (ingest_xhtml.py), applied as
#: a substring test *before* chunking. Reproduced verbatim -- not improved --
#: because the migration map must regenerate the IDs that actually shipped, and
#: filtering changes how paragraphs group into chunks. Using the new, broader
#: chrome rules here instead dropped v1 replay fidelity to 92% and failed the
#: resolution gate.
_V1_BOILERPLATE_PHRASES = (
    "Please enter your search terms",
    "Copyright and terms of use",
)


def _v1_is_boilerplate(text: str) -> bool:
    return any(phrase in text for phrase in _V1_BOILERPLATE_PHRASES)


def v1_chunks(paragraphs: list[ParsedParagraph]):
    """
    Replay the shipped pipeline's paragraph preparation and chunking.

    Mirrors `ingest_xhtml.process_work`: filter boilerplate, sort by
    (section_num, order), then forward-merge. Any divergence here shows up as
    unresolvable saved paragraphs, so it is kept deliberately literal.
    """
    prepared = sorted(
        (p for p in paragraphs if not _v1_is_boilerplate(p.text)),
        key=lambda p: (p.section_num, p.order),
    )
    return combine_paragraphs_v1(prepared)


def build_migration_map(
    work_id: str,
    paragraphs: list[ParsedParagraph],
    new_chunks: list[tuple[str, Chunk]],
) -> dict[str, str | None]:
    """
    Map every v1 document_id for this work onto its new document_id.

    Method: replay the v1 chunker over the same source paragraphs to recover the
    IDs that shipped, then for each v1 chunk find the new chunk in the same
    section whose `orders` contain the v1 chunk's `order_start`.

    The match is exact rather than fuzzy because source-paragraph ordinals come
    from the *parser*, not the chunker, so they are unchanged by this work. A v1
    chunk whose start paragraph was dropped as chrome maps to None, which the app
    treats as "this save's source text no longer exists" rather than deleting it.
    """
    # order_start -> new id, per section
    owner: dict[tuple[int, int], str] = {}
    for identifier, chunk in new_chunks:
        for order in chunk.orders:
            owner[(chunk.section_num, order)] = identifier

    mapping: dict[str, str | None] = {}
    for _text, _anchor, section_num, orders in v1_chunks(paragraphs):
        old_id = v1_document_id(work_id, section_num, orders)
        # Prefer the chunk owning the v1 chunk's first paragraph; fall back to
        # any of its paragraphs, since chrome removal may have dropped the first.
        new_id = owner.get((section_num, orders[0]))
        if new_id is None:
            for order in orders[1:]:
                new_id = owner.get((section_num, order))
                if new_id is not None:
                    break
        mapping[old_id] = new_id

    return mapping
