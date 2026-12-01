"""Tests for the four-phase chunker.

The deep-link invariant is the one worth guarding hardest: a chunk whose anchor
points somewhere other than its own first source paragraph still *looks* correct
in the output, but sends the user's "Read Online" link to the wrong passage.

Run with:  python -m unittest discover -s tests -t .
"""

import json
import unittest
from pathlib import Path

from scraper.chunker import (
    MIN_WORDS,
    TAIL_RESCUE_WORDS,
    assert_invariants,
    combine_paragraphs,
    combine_paragraphs_v1,
)
from scraper.xhtml_parser import ParsedParagraph

SECTIONS_DIR = Path("data/sections")

LONG = (
    "The first duty prescribed by God for His servants is the recognition of Him "
    "Who is the Dayspring of His Revelation and the Fountain of His laws, Who "
    "representeth the Godhead in both the Kingdom of His Cause and the world of "
    "creation, and the friends should ponder these words with care and devotion."
)  # ~55 words, above MIN_WORDS


def para(text, order, section=1, anchor=None):
    return ParsedParagraph(
        text=text, anchor_id=anchor, section_num=section, order=order
    )


class TestBackwardAttachment(unittest.TestCase):
    """The behaviour this work was asked for: an attribution joins the passage
    ABOVE it, not the one below."""

    def test_attribution_joins_preceding_chunk(self):
        chunks = combine_paragraphs(
            [
                para(LONG, 0, anchor="a1"),
                para("—Bahá’u’lláh", 1, anchor="a2"),
                para(LONG, 2, anchor="a3"),
            ]
        )
        self.assertEqual(len(chunks), 2)
        self.assertTrue(
            chunks[0].text.endswith("—Bahá’u’lláh"),
            f"attribution did not attach backwards: {chunks[0].text[-60:]!r}",
        )
        self.assertNotIn("Bahá’u’lláh", chunks[1].text[:40])

    def test_v1_attaches_the_same_attribution_forwards(self):
        """Contrast with the shipped behaviour, to document what changed."""
        v1 = combine_paragraphs_v1(
            [para(LONG, 0), para("—Bahá’u’lláh", 1), para(LONG, 2)]
        )
        # v1 makes the attribution the *opening words* of the next chunk.
        self.assertTrue(v1[1][0].startswith("—Bahá’u’lláh"))

    def test_attribution_does_not_cross_a_section_boundary(self):
        """A chunk's deep link is section-scoped, so merging across sections
        would point the link at the wrong page."""
        chunks = combine_paragraphs(
            [
                para(LONG, 0, section=1, anchor="a1"),
                para("—Bahá’u’lláh", 0, section=2, anchor="a2"),
                para(LONG, 1, section=2, anchor="a3"),
            ]
        )
        self.assertNotIn("Bahá’u’lláh", chunks[0].text[-30:])

    def test_section_opening_with_an_attribution_starts_a_chunk(self):
        """Nothing above it to attach to."""
        chunks = combine_paragraphs([para("—Bahá’u’lláh", 0), para(LONG, 1)])
        self.assertTrue(chunks[0].text.startswith("—Bahá’u’lláh"))

    def test_salutation_still_merges_forward(self):
        """Salutations open a letter, so the original forward merge is correct
        for them -- this is the deliberate asymmetry with attributions."""
        chunks = combine_paragraphs(
            [para("Dearly loved Friends,", 0, anchor="a1"), para(LONG, 1, anchor="a2")]
        )
        self.assertEqual(len(chunks), 1)
        self.assertTrue(chunks[0].text.startswith("Dearly loved Friends,"))
        # Identity comes from the FIRST paragraph, so the link points at the
        # salutation, which is where the letter begins.
        self.assertEqual(chunks[0].anchor_id, "a1")


class TestChromeRemoval(unittest.TestCase):
    def test_chrome_is_dropped_not_merged(self):
        chunks = combine_paragraphs(
            [
                para(LONG, 0, anchor="a1"),
                para("About downloads", 1),
                para("Document link:", 2),
                para(LONG, 3, anchor="a4"),
            ]
        )
        for chunk in chunks:
            self.assertNotIn("About downloads", chunk.text)
            self.assertNotIn("Document link:", chunk.text)

    def test_chunk_of_pure_chrome_disappears(self):
        self.assertEqual(
            combine_paragraphs(
                [para("About downloads", 0), para("Please enter your search terms.", 1)]
            ),
            [],
        )


class TestForwardMergeAndTailRescue(unittest.TestCase):
    def test_short_prose_merges_forward_to_min_words(self):
        shorts = [para(f"Short paragraph number {i} of the text.", i) for i in range(12)]
        chunks = combine_paragraphs(shorts)
        for chunk in chunks[:-1]:
            self.assertGreaterEqual(chunk.word_count, MIN_WORDS)

    def test_stranded_short_tail_folds_backwards(self):
        """The case that produced 282 sub-25-word chunks in the shipped corpus:
        a short final paragraph with no same-section neighbour to merge into."""
        chunks = combine_paragraphs(
            [para(LONG, 0, anchor="a1"), para("Abbreviations", 1, anchor="a2")]
        )
        self.assertEqual(len(chunks), 1)
        self.assertIn("Abbreviations", chunks[0].text)
        self.assertEqual(chunks[0].anchor_id, "a1")

    def test_first_chunk_in_section_is_not_rescued_backwards(self):
        """It has no predecessor in its own section; folding it into the previous
        section's chunk would corrupt that chunk's deep link."""
        chunks = combine_paragraphs(
            [
                para(LONG, 0, section=1, anchor="a1"),
                para("Abbreviations", 0, section=2, anchor="a2"),
            ]
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1].section_num, 2)

    def test_no_tiny_chunks_survive_within_a_section(self):
        paras = [para(LONG, 0)] + [para(f"Tiny {i}.", i + 1) for i in range(5)]
        for chunk in combine_paragraphs(paras):
            self.assertGreaterEqual(chunk.word_count, TAIL_RESCUE_WORDS)


class TestApparatusFlagging(unittest.TestCase):
    def test_pure_citation_run_is_flagged(self):
        refs = [para(f"Qur’án {i}:{i + 1}.", i) for i in range(1, 25)]
        chunks = combine_paragraphs(refs)
        self.assertTrue(any(c.is_apparatus for c in chunks))

    def test_prose_is_not_flagged(self):
        chunks = combine_paragraphs([para(LONG, 0), para(LONG, 1)])
        for chunk in chunks:
            self.assertFalse(chunk.is_apparatus)


class TestDeepLinkInvariant(unittest.TestCase):
    def test_identity_comes_from_the_first_source_paragraph(self):
        paras = [
            para(LONG, 5, section=3, anchor="first"),
            para("—Bahá’u’lláh", 6, section=3, anchor="second"),
            para("Haifa, Palestine,", 7, section=3, anchor="third"),
        ]
        chunks = combine_paragraphs(paras)
        self.assertEqual(chunks[0].anchor_id, "first")
        self.assertEqual(chunks[0].order_start, 5)
        self.assertEqual(chunks[0].section_num, 3)
        assert_invariants(chunks, paras)

    def test_assert_invariants_catches_anchor_drift(self):
        """The guard must actually fire, or it is decoration."""
        paras = [para(LONG, 0, anchor="a1"), para(LONG, 1, anchor="a2")]
        chunks = combine_paragraphs(paras)
        chunks[0].anchor_id = "tampered"
        with self.assertRaises(AssertionError):
            assert_invariants(chunks, paras)

    def test_assert_invariants_catches_duplicate_source_use(self):
        paras = [para(LONG, 0, anchor="a1"), para(LONG, 1, anchor="a2")]
        chunks = combine_paragraphs(paras)
        chunks[0].orders.append(chunks[-1].order_start)
        with self.assertRaises(AssertionError):
            assert_invariants(chunks, paras)

    def test_empty_input(self):
        self.assertEqual(combine_paragraphs([]), [])


@unittest.skipUnless(SECTIONS_DIR.exists(), "data/sections not present (gitignored)")
class TestCorpusRegression(unittest.TestCase):
    """Whole-corpus outcomes, against the shipped paragraphs.json baseline."""

    @classmethod
    def setUpClass(cls):
        from scraper.parse_cache import load_sections

        works = {}
        for section in load_sections(SECTIONS_DIR, verbose=False):
            if section.work_id in works:
                works[section.work_id].paragraphs.extend(section.paragraphs)
            else:
                works[section.work_id] = section

        cls.chunks = []
        for work in works.values():
            paras = sorted(work.paragraphs, key=lambda p: (p.section_num, p.order))
            chunks = combine_paragraphs(paras)
            assert_invariants(chunks, paras)  # every work, every build
            cls.chunks.extend(chunks)

        baseline = Path("paragraphs.json")
        cls.old_word_counts = (
            [len(p["text"].split()) for p in json.loads(baseline.read_text())]
            if baseline.exists()
            else None
        )

    def test_chunk_count_in_expected_band(self):
        """Lower than the shipped 22,133 because ~1,400 chrome chunks are gone
        and trivial lines now fold into neighbours instead of standing alone."""
        self.assertGreater(len(self.chunks), 20_000)
        self.assertLess(len(self.chunks), 23_500)

    def test_tiny_chunks_eliminated(self):
        counts = [c.word_count for c in self.chunks]
        self.assertEqual(sum(1 for w in counts if w < 8), 0)
        self.assertLessEqual(sum(1 for w in counts if w < 25), 40)

    @unittest.skipIf(not Path("paragraphs.json").exists(), "no baseline")
    def test_improves_on_shipped_baseline(self):
        counts = [c.word_count for c in self.chunks]
        for threshold in (8, 15, 20, 25):
            new = sum(1 for w in counts if w < threshold)
            old = sum(1 for w in self.old_word_counts if w < threshold)
            self.assertLessEqual(
                new, old, f"regression at <{threshold} words: {new} vs baseline {old}"
            )

    def test_website_chrome_substantially_removed(self):
        markers = [
            "About downloads",
            "Document link:",
            "Publications are available",
            "International Community",
            "More about the life",
            "Please enter your search",
        ]
        affected = sum(1 for c in self.chunks if any(m in c.text for m in markers))
        # Shipped corpus had 1,407.
        self.assertLess(affected, 100)

    def test_attributions_now_end_chunks(self):
        """Direct evidence the backward merge took effect over real data."""
        import re

        pattern = re.compile(r"(—|–)\s*(Bahá’u’lláh|‘Abdu’l‑Bahá)\s*$")
        ending = sum(1 for c in self.chunks if pattern.search(c.text))
        self.assertGreater(ending, 50)

    def test_every_chunk_within_one_section(self):
        for chunk in self.chunks:
            self.assertIsInstance(chunk.section_num, int)
            self.assertEqual(chunk.order_start, min(chunk.orders))


if __name__ == "__main__":
    unittest.main()
