"""Tests for the canonical corpus fold.

Run with:  python -m unittest discover -s tests -t .
"""

import unittest

from scraper.normalize import (
    DELETE_SET,
    FOLD_MAP,
    SPACE_SET,
    fold,
    fts5_match_expression,
    fts5_phrase_expression,
    query_tokens,
)


class TestFoldCollapsesSpellings(unittest.TestCase):
    """The whole point of the fold: every spelling of a name becomes one token.

    This is what makes the lexical arm work at all. SQLite's unicode61 tokenizer
    treats U+2019 as a separator, so indexing raw text makes "Baha'u'llah" three
    tokens and a query of "bahaullah" match nothing.
    """

    def test_bahaullah_variants(self):
        for variant in [
            "Bahá’u’lláh",      # U+2019, acute accents (corpus form)
            "Baha'u'llah",      # ASCII apostrophe, no accents (typed form)
            "Bahaullah",        # bare
            "BAHA'U'LLAH",      # shouting
            "bahá'u'lláh",      # lowercase with accents
        ]:
            self.assertEqual(fold(variant), "bahaullah", f"variant={variant!r}")

    def test_abdul_baha_variants(self):
        for variant in [
            "‘Abdu’l‑Bahá",     # U+2018/U+2019 + U+2011 non-breaking hyphen
            "'Abdu'l-Bahá",     # ASCII apostrophe + ASCII hyphen
            "Abdul-Baha",
            "abdulbaha",
        ]:
            self.assertEqual(fold(variant), "abdulbaha", f"variant={variant!r}")

    def test_transliterated_title_variants(self):
        for variant in ["Kitáb-i-Íqán", "kitab-i-iqan", "Kitab-i-Iqan"]:
            self.assertEqual(fold(variant), "kitabiiqan", f"variant={variant!r}")

    def test_underdot_consonants(self):
        self.assertEqual(
            fold("Ḥusayn Ṣáḍiq Ṭáhirih Ẓuhúr"), "husayn sadiq tahirih zuhur"
        )


class TestFoldInvariants(unittest.TestCase):
    def test_output_is_pure_ascii(self):
        """The property that makes Swift parity structural rather than hopeful."""
        sources = [
            "Bahá’u’lláh — “the Glory of God” … ¶42",
            "Ḥaifá, Palestine; ½ of £5 © 2026",
            "‘Abdu’l‑Bahá⁠ wrote‎ thus",
        ]
        for src in sources:
            folded = fold(src)
            self.assertTrue(
                all(ord(c) < 128 for c in folded),
                f"non-ASCII survived fold({src!r}) -> {folded!r}",
            )

    def test_separators_become_spaces_not_joins(self):
        """Dashes between words must separate; apostrophes within words must not."""
        self.assertEqual(fold("peace—war"), "peace war")
        self.assertEqual(fold("peace–war"), "peace war")
        self.assertEqual(fold("O’Brien"), "obrien")

    def test_hyphen_joins_rather_than_separates(self):
        # Consequence of the delete-joiners rule, recorded deliberately: both
        # hyphen spellings of a transliteration must collapse identically, which
        # also joins ordinary compounds.
        self.assertEqual(fold("well-being"), "wellbeing")

    def test_whitespace_collapsed_and_trimmed(self):
        self.assertEqual(fold("  the   unity \n of  mankind  "), "the unity of mankind")

    def test_empty_and_blank(self):
        self.assertEqual(fold(""), "")
        self.assertEqual(fold("   "), "")
        self.assertEqual(fold("—"), "")

    def test_idempotent(self):
        """Folding a folded string must be a no-op, or the FTS index and the
        query path can disagree depending on how many times each folded."""
        for src in ["Bahá’u’lláh spoke", "Kitáb-i-Íqán", "peace—war", "½ ² ©"]:
            once = fold(src)
            self.assertEqual(fold(once), once, f"not idempotent for {src!r}")

    def test_decomposed_input_matches_precomposed(self):
        """NFC normalisation must make "a" + U+0301 equal to U+00E1."""
        self.assertEqual(fold("Bahá"), fold("Bahá"))

    def test_table_partitions_are_disjoint(self):
        """A scalar in two tables would make the fold order-dependent."""
        self.assertFalse(DELETE_SET & SPACE_SET)
        self.assertFalse(DELETE_SET & set(FOLD_MAP))
        self.assertFalse(SPACE_SET & set(FOLD_MAP))


class TestFTS5QueryConstruction(unittest.TestCase):
    def test_tokens_are_quoted(self):
        """Unquoted input containing FTS5 operators makes sqlite3_prepare_v3
        *fail* rather than degrade, so quoting is the syntax guard."""
        for hostile in ["NOT", "OR", "NEAR", "a NEAR b", "foo:bar", "-x", "^y", '"']:
            expr = fts5_match_expression(hostile)
            if expr:
                self.assertNotIn(
                    '""', expr, f"empty quoted term for {hostile!r}: {expr!r}"
                )
                # Every bare token must be wrapped.
                self.assertTrue(expr.startswith('"'), f"{hostile!r} -> {expr!r}")

    def test_hostile_input_is_executable(self):
        """The real assertion: SQLite must accept whatever we generate."""
        import sqlite3

        db = sqlite3.connect(":memory:")
        db.execute("create virtual table t using fts5(x, content='')")
        db.execute("insert into t(rowid, x) values (1, 'unity of mankind')")
        for hostile in [
            "NOT", "OR", "AND", "NEAR", "a NEAR b", "foo:bar", "-x", "^y",
            '"', "((", "*", "unity AND NOT peace", "a OR (b NEAR c)",
        ]:
            expr = fts5_match_expression(hostile)
            if not expr:
                continue
            # Must not raise sqlite3.OperationalError.
            db.execute("select rowid from t where t match ?", (expr,)).fetchall()

    def test_last_token_gets_prefix_star(self):
        self.assertEqual(fts5_match_expression("unity"), '"unity"*')
        self.assertEqual(
            fts5_match_expression("unity mankind"), '"unity" OR "mankind"*'
        )
        self.assertEqual(
            fts5_match_expression("unity", prefix_last=False), '"unity"'
        )

    def test_query_folds_before_tokenising(self):
        self.assertEqual(query_tokens("Bahá’u’lláh covenant"), ["bahaullah", "covenant"])

    def test_empty_query_yields_empty_expression(self):
        """Callers must treat "" as 'skip the lexical arm'; passing an empty
        MATCH to SQLite is an error."""
        for blank in ["", "   ", "—", "...", "©"]:
            self.assertEqual(fts5_match_expression(blank), "")

    def test_phrase_expression_requires_two_tokens(self):
        self.assertEqual(fts5_phrase_expression("unity"), "")
        self.assertEqual(
            fts5_phrase_expression("Bahá’u’lláh covenant"), '"bahaullah covenant"'
        )


if __name__ == "__main__":
    unittest.main()
