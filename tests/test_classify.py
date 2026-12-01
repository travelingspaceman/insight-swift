"""Tests for the source-paragraph classifier.

Two layers:
  - Shape tests: the specification. These say what each rule is *for*.
  - Corpus regression tests: a fence. The counts are what the current corpus
    produces; a change to them means the classifier's behaviour moved and the
    diff needs looking at, not that the number is sacred.

Corpus tests are skipped when data/sections is absent (it is gitignored), so the
shape tests still run on a fresh clone.

Run with:  python -m unittest discover -s tests -t .
"""

import collections
import unittest
from pathlib import Path

from scraper.classify import ParagraphClass as PC
from scraper.classify import chrome_reason, classify, classify_sequence

SECTIONS_DIR = Path("data/sections")


class TestChrome(unittest.TestCase):
    """Website furniture is dropped, not merged. Forward-merging it pastes the
    website onto the front of a real passage, and because the embedding model
    truncates, chrome at the head can consume the whole token window."""

    def test_known_chrome_dropped(self):
        for text in [
            "About downloads",
            "Publications are available in the following formats for download and use:",
            "Please enter your search terms.",
            "Document link:",
            "© 2026 Bahá’í International Community",
            "Copyright and terms of use",
            "More about the life and ministry of ‘Abdu’l‑Bahá »",
            "More about the life and mission of Bahá’u’lláh »",
            "More about the Universal House of Justice »",
            "Downloads to come",
        ]:
            self.assertIs(classify(text), PC.CHROME, f"text={text!r}")

    def test_chrome_patterns_are_anchored_not_substring(self):
        """Substring matching would eventually delete real prose. A passage that
        merely mentions a chrome phrase must survive."""
        for text in [
            "He spoke about downloads of the sacred text in many formats, and of "
            "the duty of every believer to study the Word of God with care.",
            "The document link between these two revelations is a matter of "
            "profound significance to every student of the Faith and its history.",
        ]:
            self.assertIsNot(classify(text), PC.CHROME, f"text={text!r}")

    def test_chrome_reason_is_reported(self):
        self.assertEqual(chrome_reason("About downloads"), "about-downloads")
        self.assertIsNone(chrome_reason("The oneness of mankind"))

    def test_blank_is_chrome(self):
        for text in ["", "   ", "»", "©"]:
            self.assertIs(classify(text), PC.CHROME, f"text={text!r}")


class TestTrailing(unittest.TestCase):
    """Attributions and sign-offs belong to the passage ABOVE them. The old
    chunker merged them forward, making them the opening words of the next
    passage."""

    def test_dash_attributions(self):
        for text in ["—Bahá’u’lláh", "—‘Abdu’l‑Bahá", "– Bahá’u’lláh", "-Shoghi Effendi"]:
            self.assertIs(classify(text), PC.TRAILING, f"text={text!r}")

    def test_bare_institutional_names(self):
        for text in [
            "The Universal House of Justice",
            "UNIVERSAL HOUSE OF JUSTICE",
            "[signed: The Universal House of Justice]",
            "of the Universal House of Justice",
            "Department of the Secretariat",
        ]:
            self.assertIs(classify(text), PC.TRAILING, f"text={text!r}")

    def test_sign_offs(self):
        for text in [
            "Your true brother,",
            "With loving Bahá’í greetings,",
            "Your brother and co-worker,",
            "Your devoted brother,",
        ]:
            self.assertIs(classify(text), PC.TRAILING, f"text={text!r}")

    def test_long_paragraph_opening_with_a_name_is_prose(self):
        """The guard that protects real prose. Without MAX_TRIVIAL_WORDS this
        would be swallowed into the preceding chunk."""
        text = (
            "Bahá’u’lláh has come into this world. He has renewed that springtime. "
            "The same fragrances are wafting; the same heat of the Sun is giving life."
        )
        self.assertIs(classify(text), PC.PROSE)

    def test_long_paragraph_opening_with_a_dash_is_prose(self):
        text = (
            "—and so it came to pass that the believers, scattered though they were "
            "across many lands, arose with one accord to serve the Cause of God."
        )
        self.assertIs(classify(text), PC.PROSE)


class TestLeadingNotTrailing(unittest.TestCase):
    """Headings and salutations open the passage BELOW. Attaching them upward
    corrupts the preceding chunk, so these are the dangerous false positives."""

    def test_numeral_dividers_are_headings(self):
        """These match the dash-attribution shape exactly but are section
        dividers (Gleanings uses this form throughout)."""
        for text in ["– XXVIII –", "— LXXXIV —", "- CXXXII -", "III", "— 42 —"]:
            self.assertIs(classify(text), PC.LEADING, f"text={text!r}")

    def test_letter_date_titles_are_headings(self):
        """In Bahá'í Administration each letter is *titled* by its date. Caught
        by the place-line shape, and following a sign-off these would inherit
        TRAILING and be glued onto the previous letter."""
        for text in ["Letter of January 29th, 1925.", "Letter of December 23rd, 1922"]:
            self.assertIs(
                classify(text, prev_class=PC.TRAILING), PC.LEADING, f"text={text!r}"
            )

    def test_chapter_titles_are_not_place_lines(self):
        for text in [
            "Upheavals in Mázindarán, Nayríz and Zanján",
            "The Days of Há, Intercalary Days.",
        ]:
            self.assertIsNot(
                classify(text, prev_class=PC.TRAILING), PC.TRAILING, f"text={text!r}"
            )

    def test_salutations_and_invocations(self):
        for text in [
            "Dearly loved Friends,",
            "To the Bahá’ís of the World",
            "Dear Bahá’í Friends,",
            "He is God.",
            "He is the All-Glorious.",
        ]:
            self.assertIs(classify(text), PC.LEADING, f"text={text!r}")

    def test_editorial_notes(self):
        for text in [
            "Notes by Joseph H. Hannen",
            "Compiled by the Research Department of the Universal House of Justice",
            "Translated By Shoghi Effendi",
            "From Stenographic Notes",
        ]:
            self.assertIs(classify(text), PC.LEADING, f"text={text!r}")


class TestPositionDependentDatelines(unittest.TestCase):
    """A place/date line is textually identical whether it opens or closes a
    letter. Position is the only disambiguator."""

    def test_dateline_after_signoff_closes_the_block(self):
        self.assertIs(
            classify("Haifa, Palestine,", prev_class=PC.TRAILING), PC.TRAILING
        )
        self.assertIs(
            classify("January 29th, 1925.", prev_class=PC.TRAILING), PC.TRAILING
        )

    def test_dateline_after_prose_heads_the_passage(self):
        self.assertIs(classify("Haifa, Palestine,", prev_class=PC.PROSE), PC.LEADING)
        self.assertIs(classify("April 11, 1933.", prev_class=PC.PROSE), PC.LEADING)

    def test_chrome_does_not_break_a_closing_block(self):
        """Chrome is interleaved page furniture; it must be transparent to the
        positional rule or a closing block splits in two."""
        result = classify_sequence(
            [
                "…and thus the Cause advanced in that land.",
                "Your true brother,",
                "About downloads",
                "Haifa, Palestine,",
            ]
        )
        self.assertEqual(
            result, [PC.PROSE, PC.TRAILING, PC.CHROME, PC.TRAILING]
        )


class TestApparatus(unittest.TestCase):
    """Endnote runs are kept and flagged, not dropped: they are searchable
    lexically but excluded from the semantic arms, where a citation blob
    otherwise outranks prose."""

    def test_scripture_citations(self):
        for text in ["Qur’án 8:42.", "Cf. Qur’án 19:98.", "See note 26.", "Ibid., p. 71."]:
            self.assertIs(classify(text), PC.APPARATUS, f"text={text!r}")

    def test_citation_run(self):
        text = (
            "Qur’án 76:5. Nabíl of Qá’in was his title. Qur’án 5:59. The kran was "
            "20 sháhís. Cf. Webster, op. cit. Qur’án 89:27–30."
        )
        self.assertIs(classify(text), PC.APPARATUS)

    def test_prose_mentioning_one_citation_is_prose(self):
        text = (
            "The Blessed Beauty revealed these words concerning the station of the "
            "true seeker, and the friends should ponder them deeply in their hearts "
            "as they strive to serve the Cause in these momentous days."
        )
        self.assertIs(classify(text), PC.PROSE)


@unittest.skipUnless(SECTIONS_DIR.exists(), "data/sections not present (gitignored)")
class TestCorpusRegression(unittest.TestCase):
    """Fence against classifier drift over the real corpus."""

    @classmethod
    def setUpClass(cls):
        from scraper.parse_cache import load_sections

        cls.counts = collections.Counter()
        cls.chrome_reasons = collections.Counter()
        cls.trailing = []
        for section in load_sections(SECTIONS_DIR, verbose=False):
            texts = [p.text for p in sorted(section.paragraphs, key=lambda x: x.order)]
            for text, kind in zip(texts, classify_sequence(texts)):
                cls.counts[kind] += 1
                if kind is PC.CHROME:
                    cls.chrome_reasons[chrome_reason(text)] += 1
                elif kind is PC.TRAILING:
                    cls.trailing.append(text.strip())

    def test_total_source_paragraphs(self):
        self.assertEqual(sum(self.counts.values()), 41086)

    def test_chrome_rule_counts(self):
        """One count per page template. A change here means bahai.org's markup
        changed and the chrome rules need revisiting."""
        self.assertEqual(self.chrome_reasons["about-downloads"], 1334)
        self.assertEqual(self.chrome_reasons["downloads-formats"], 1334)
        self.assertEqual(self.chrome_reasons["search-box"], 667)
        self.assertEqual(self.chrome_reasons["document-link"], 667)
        self.assertEqual(self.chrome_reasons["copyright"], 667)
        self.assertEqual(self.chrome_reasons["more-about"], 433)

    def test_class_distribution(self):
        total = sum(self.counts.values())
        # Chrome is ~19% of raw paragraphs. If this collapses, the rules stopped
        # matching; if it spikes, they started eating prose.
        self.assertAlmostEqual(self.counts[PC.CHROME] / total, 0.189, delta=0.02)
        self.assertGreater(self.counts[PC.PROSE] / total, 0.65)

    def test_key_trailing_attributions_found(self):
        counts = collections.Counter(self.trailing)
        self.assertEqual(counts["The Universal House of Justice"], 126)
        self.assertEqual(counts["—Bahá’u’lláh"], 107)
        self.assertEqual(counts["—‘Abdu’l‑Bahá"], 91)
        self.assertEqual(counts["[signed: The Universal House of Justice]"], 81)
        self.assertEqual(counts["Your true brother,"], 23)
        self.assertEqual(counts["With loving Bahá’í greetings,"], 22)

    def test_no_heading_false_positives_in_trailing(self):
        """The audited failure modes must stay fixed. Each of these, attached
        upward, corrupts the preceding chunk."""
        for bad in self.trailing:
            self.assertNotIn("XXVIII", bad)
            self.assertNotIn("LXXX", bad)
            self.assertFalse(bad.startswith("Letter of"), bad)
            self.assertNotIn("Upheavals", bad)

    def test_trailing_entries_are_short(self):
        """Every backward-attached paragraph must be a fragment. A long one
        means a rule is swallowing prose."""
        for bad in self.trailing:
            self.assertLessEqual(len(bad.split()), 12, f"long TRAILING: {bad!r}")


if __name__ == "__main__":
    unittest.main()
