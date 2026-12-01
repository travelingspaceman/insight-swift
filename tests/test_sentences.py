"""Tests for sentence splitting and UTF-16 offsets.

A wrong offset is invisible in the data but highlights the wrong words on screen,
so the round-trip property is checked for every chunk at build time and asserted
here on the shapes most likely to break it.

Run with:  python -m unittest discover -s tests -t .
"""

import unittest
from pathlib import Path

from scraper.sentences import (
    MIN_SENTENCE_WORDS,
    assert_offsets,
    split_sentences,
    utf16_length,
)

SECTIONS_DIR = Path("data/sections")

A = "The first duty prescribed by God for His servants is the recognition of Him."
B = "He Who is the Dayspring of His Revelation hath spoken thus unto all peoples."
C = "Blessed is the man that hath turned his face towards God on this great Day."


class TestBasicSplitting(unittest.TestCase):
    def test_splits_on_sentence_boundaries(self):
        self.assertEqual([s.text for s in split_sentences(f"{A} {B} {C}")], [A, B, C])

    def test_ordinals_are_contiguous_from_zero(self):
        sentences = split_sentences(f"{A} {B} {C}")
        self.assertEqual([s.ordinal for s in sentences], [0, 1, 2])

    def test_question_and_exclamation(self):
        text = (
            "Hast thou considered the station of the true seeker in these days? "
            "Verily it is a station of surpassing glory and exaltation! "
            "Ponder this matter in thine heart with care and devotion."
        )
        self.assertEqual(len(split_sentences(text)), 3)

    def test_empty_and_blank(self):
        for text in ["", "   ", "\n\n"]:
            self.assertEqual(split_sentences(text), [])

    def test_single_sentence(self):
        self.assertEqual([s.text for s in split_sentences(A)], [A])


class TestAbbreviationsAreNotBoundaries(unittest.TestCase):
    """Over-splitting is the worse failure: a fragment produces a meaningless
    vector that still competes for a top-k slot."""

    def test_reference_abbreviations(self):
        for abbreviation in ["vol. 2", "p. 71", "pp. 12", "cf. Qur’án", "ch. IV"]:
            text = f"He cited {abbreviation} of the work in that passage. {B}"
            sentences = split_sentences(text)
            self.assertEqual(len(sentences), 2, f"{abbreviation!r} -> {sentences}")

    def test_titles(self):
        text = f"The letter was addressed to Dr. Forel of Switzerland. {B}"
        self.assertEqual(len(split_sentences(text)), 2)

    def test_initials_in_names(self):
        text = f"The account given by J. E. Esslemont is a reliable one indeed. {B}"
        self.assertEqual(len(split_sentences(text)), 2)

    def test_scripture_reference_merges_into_following_sentence(self):
        """A bare citation is below MIN_SENTENCE_WORDS, so it folds forward
        rather than standing as its own fragment."""
        sentences = split_sentences(f"Cf. Qur’án 2:156. {B}")
        self.assertEqual(len(sentences), 1)
        self.assertTrue(sentences[0].text.startswith("Cf."))


class TestFragmentMerging(unittest.TestCase):
    def test_no_sentence_below_minimum_words(self):
        text = f"{A} Yes. Indeed. {B} So be it. {C}"
        for sentence in split_sentences(text):
            self.assertGreaterEqual(
                len(sentence.text.split()),
                MIN_SENTENCE_WORDS,
                f"fragment survived: {sentence.text!r}",
            )

    def test_attribution_tail_merges_into_preceding_sentence(self):
        """Phase 1 of the chunker appends attributions, so every chunk of a
        quotation now ends with one. It must not become its own sentence."""
        sentences = split_sentences(f"{A} {B} —Bahá’u’lláh")
        self.assertTrue(sentences[-1].text.endswith("—Bahá’u’lláh"))
        self.assertEqual(len(sentences), 2)

    def test_leading_fragment_merges_forward(self):
        sentences = split_sentences(f"He is God. {A} {B}")
        self.assertTrue(sentences[0].text.startswith("He is God."))


class TestUTF16Offsets(unittest.TestCase):
    def test_round_trip_with_ascii(self):
        text = f"{A} {B} {C}"
        assert_offsets(text, split_sentences(text))

    def test_round_trip_with_accented_text(self):
        """The corpus is dense with accented transliteration, so offsets must
        survive multi-byte UTF-8 that is still single-unit UTF-16."""
        text = (
            "Bahá’u’lláh revealed these words in the Kitáb-i-Íqán for all people. "
            "Ḥusayn and Ṣáḍiq and Ṭáhirih arose to serve the Cause in those days. "
            "‘Abdu’l‑Bahá journeyed to the West to proclaim the oneness of mankind."
        )
        sentences = split_sentences(text)
        self.assertEqual(len(sentences), 3)
        assert_offsets(text, sentences)

    def test_round_trip_with_astral_characters(self):
        """A surrogate pair occupies two UTF-16 units but one Python character.
        Python indices would silently desynchronise from Swift here."""
        text = f"A seal 𝄞 marks that passage in the manuscript copy. {B}"
        sentences = split_sentences(text)
        assert_offsets(text, sentences)
        # Prove the distinction is real rather than incidental.
        self.assertGreater(utf16_length(text), len(text) - 1)

    def test_utf16_length_counts_units_not_characters(self):
        self.assertEqual(utf16_length("abc"), 3)
        self.assertEqual(utf16_length("Bahá"), 4)   # BMP: 1 unit each
        self.assertEqual(utf16_length("𝄞"), 2)       # astral: surrogate pair

    def test_offsets_are_ordered_and_non_overlapping(self):
        text = f"{A} {B} {C}"
        sentences = split_sentences(text)
        for earlier, later in zip(sentences, sentences[1:]):
            self.assertLessEqual(
                earlier.utf16_start + earlier.utf16_len, later.utf16_start
            )

    def test_assert_offsets_catches_a_bad_offset(self):
        """The guard must actually fire, or it is decoration."""
        from dataclasses import replace

        text = f"{A} {B}"
        sentences = split_sentences(text)
        tampered = [replace(sentences[0], utf16_start=sentences[0].utf16_start + 3)]
        with self.assertRaises(AssertionError):
            assert_offsets(text, tampered)

    def test_assert_offsets_catches_dropped_text(self):
        text = f"{A} {B} {C}"
        sentences = split_sentences(text)
        with self.assertRaises(AssertionError):
            assert_offsets(text, sentences[:1])  # B and C unaccounted for


@unittest.skipUnless(SECTIONS_DIR.exists(), "data/sections not present (gitignored)")
class TestCorpusRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scraper.chunker import combine_paragraphs
        from scraper.parse_cache import load_sections

        works = {}
        for section in load_sections(SECTIONS_DIR, verbose=False):
            if section.work_id in works:
                works[section.work_id].paragraphs.extend(section.paragraphs)
            else:
                works[section.work_id] = section

        cls.chunks = []
        for work in works.values():
            cls.chunks.extend(
                combine_paragraphs(
                    sorted(work.paragraphs, key=lambda p: (p.section_num, p.order))
                )
            )

    def test_offsets_round_trip_for_every_chunk(self):
        """The whole-corpus guarantee. Build-time assertion, run here too."""
        for chunk in self.chunks:
            assert_offsets(chunk.text, split_sentences(chunk.text))

    def test_sentence_count_in_expected_band(self):
        total = sum(len(split_sentences(c.text)) for c in self.chunks)
        self.assertGreater(total, 90_000)
        self.assertLess(total, 110_000)

    def test_no_fragments_anywhere_in_the_corpus(self):
        for chunk in self.chunks:
            for sentence in split_sentences(chunk.text):
                self.assertGreaterEqual(
                    len(sentence.text.split()), MIN_SENTENCE_WORDS, sentence.text
                )

    def test_every_chunk_yields_at_least_one_sentence(self):
        for chunk in self.chunks:
            self.assertGreater(
                len(split_sentences(chunk.text)), 0, f"no sentences: {chunk.text[:80]!r}"
            )


if __name__ == "__main__":
    unittest.main()
