"""Tests for stable document IDs and the v1 -> v2 migration map.

The migration map is load-bearing for this release: backward-attaching a trivial
paragraph that currently starts a chunk necessarily destroys that chunk's old ID,
so without a correct map every affected saved paragraph is orphaned.

Run with:  python -m unittest discover -s tests -t .
"""

import json
import unittest
from pathlib import Path

from scraper.chunker import Chunk, combine_paragraphs
from scraper.corpus_ids import (
    MIN_RESOLUTION,
    assign_ids,
    build_migration_map,
    document_id,
    v1_chunks,
    v1_document_id,
)
from scraper.xhtml_parser import ParsedParagraph

SECTIONS_DIR = Path("data/sections")
BASELINE = Path("paragraphs.json")

LONG = (
    "The first duty prescribed by God for His servants is the recognition of Him "
    "Who is the Dayspring of His Revelation and the Fountain of His laws, Who "
    "representeth the Godhead in both the Kingdom of His Cause and the world of "
    "creation, and the friends should ponder these words with care and devotion."
)


def para(text, order, section=1, anchor=None):
    return ParsedParagraph(
        text=text, anchor_id=anchor, section_num=section, order=order
    )


class TestIDDerivation(unittest.TestCase):
    def test_anchored_id_uses_the_bahai_org_anchor(self):
        chunk = Chunk(text="x", anchor_id="169763327", section_num=14, orders=[3])
        self.assertEqual(
            document_id("gems-divine-mysteries", chunk),
            "gems-divine-mysteries:s14:a169763327",
        )

    def test_anchorless_id_falls_back_to_a_text_hash(self):
        chunk = Chunk(text="Some text", anchor_id=None, section_num=1, orders=[0])
        identifier = document_id("work", chunk)
        self.assertTrue(identifier.startswith("work:s1:h"))
        self.assertEqual(len(identifier.split(":h")[1]), 12)

    def test_id_is_independent_of_where_the_chunk_ENDS(self):
        """The stability property that makes future re-chunking free: the ID
        derives from the chunk's start anchor, not its extent."""
        short = Chunk(text="opening", anchor_id="abc", section_num=2, orders=[5])
        extended = Chunk(
            text="opening plus much more text",
            anchor_id="abc",
            section_num=2,
            orders=[5, 6, 7],
        )
        self.assertEqual(document_id("w", short), document_id("w", extended))

    def test_hash_id_folds_text_so_accents_do_not_change_it(self):
        """Re-scraping with different quote characters must not churn IDs."""
        a = Chunk(text="Bahá’u’lláh spoke", anchor_id=None, section_num=1, orders=[0])
        b = Chunk(text="Baha'u'llah spoke", anchor_id=None, section_num=1, orders=[0])
        self.assertEqual(document_id("w", a), document_id("w", b))

    def test_collisions_get_an_ordinal_suffix(self):
        duplicate = [
            Chunk(text="t", anchor_id="same", section_num=1, orders=[0]),
            Chunk(text="t", anchor_id="same", section_num=1, orders=[1]),
        ]
        ids = [i for i, _ in assign_ids("w", duplicate)]
        self.assertEqual(ids[0], "w:s1:asame")
        self.assertEqual(ids[1], "w:s1:asame:1")
        self.assertEqual(len(set(ids)), 2)


class TestV1Replay(unittest.TestCase):
    def test_v1_id_format_matches_what_shipped(self):
        self.assertEqual(v1_document_id("w", 3, [7]), "w_s3_p7")
        self.assertEqual(v1_document_id("w", 3, [7, 8, 9]), "w_s3_p7-9")

    def test_v1_replay_applies_the_shipped_boilerplate_filter(self):
        """ingest_xhtml filtered these two phrases BEFORE chunking. Omitting the
        filter regroups paragraphs and produces IDs that never shipped -- it cost
        8 points of migration resolution."""
        paragraphs = [
            para(LONG, 0),
            para("Please enter your search terms.", 1),
            para(LONG, 2),
        ]
        orders = [o for _t, _a, _s, o in v1_chunks(paragraphs)]
        self.assertNotIn(1, [o for group in orders for o in group])


class TestMigrationMap(unittest.TestCase):
    def test_old_id_maps_to_the_chunk_containing_its_start_paragraph(self):
        paragraphs = [
            para(LONG, 0, anchor="a0"),
            para("—Bahá’u’lláh", 1, anchor="a1"),
            para(LONG, 2, anchor="a2"),
        ]
        new = assign_ids("w", combine_paragraphs(paragraphs))
        mapping = build_migration_map("w", paragraphs, new)

        # v1 made order 0 its own chunk and order 1 the start of the next.
        self.assertEqual(mapping["w_s1_p0"], "w:s1:aa0")
        # Order 1 was backward-attached, so its old chunk now resolves to the
        # chunk that absorbed it -- not to None.
        self.assertEqual(mapping["w_s1_p1-2"], "w:s1:aa0")

    def test_chrome_only_old_chunk_maps_to_none(self):
        paragraphs = [
            para(LONG, 0, anchor="a0"),
            para("About downloads", 1, anchor="a1"),
            para("Document link:", 2, anchor="a2"),
        ]
        new = assign_ids("w", combine_paragraphs(paragraphs))
        mapping = build_migration_map("w", paragraphs, new)
        self.assertIn(None, mapping.values())

    def test_every_v1_id_is_present_in_the_map(self):
        """A missing key is worse than a None value: None is "source text gone",
        a missing key is "we don't know", and the app cannot distinguish them."""
        paragraphs = [para(LONG, i, anchor=f"a{i}") for i in range(6)]
        new = assign_ids("w", combine_paragraphs(paragraphs))
        mapping = build_migration_map("w", paragraphs, new)
        for _t, _a, section, orders in v1_chunks(paragraphs):
            self.assertIn(v1_document_id("w", section, orders), mapping)


@unittest.skipUnless(
    SECTIONS_DIR.exists() and BASELINE.exists(), "corpus or baseline absent"
)
class TestCorpusRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scraper.parse_cache import load_sections

        works = {}
        for section in load_sections(SECTIONS_DIR, verbose=False):
            if section.work_id in works:
                works[section.work_id].paragraphs.extend(section.paragraphs)
            else:
                works[section.work_id] = section

        cls.ids = []
        cls.anchored = 0
        cls.migration = {}
        for work_id, work in works.items():
            paragraphs = sorted(
                work.paragraphs, key=lambda p: (p.section_num, p.order)
            )
            assigned = assign_ids(work_id, combine_paragraphs(paragraphs))
            cls.ids.extend(i for i, _ in assigned)
            cls.anchored += sum(1 for _, c in assigned if c.anchor_id)
            cls.migration.update(
                build_migration_map(work_id, paragraphs, assigned)
            )

        cls.shipped = [p["document_id"] for p in json.loads(BASELINE.read_text())]

    def test_ids_are_globally_unique(self):
        self.assertEqual(len(self.ids), len(set(self.ids)))

    def test_most_ids_are_anchor_derived(self):
        """Anchor-derived IDs are the stable ones; the hash fallback changes if
        the chunk's text changes."""
        self.assertGreater(self.anchored / len(self.ids), 0.93)

    def test_migration_resolves_every_shipped_id(self):
        """The gate. Each shipped ID must either relink or be explained as
        dropped chrome -- never simply unknown."""
        unresolved = [s for s in self.shipped if s not in self.migration]
        self.assertEqual(
            unresolved[:5], [], f"{len(unresolved)} shipped ids unresolved"
        )

        relinked = sum(1 for s in self.shipped if self.migration.get(s))
        explained = sum(
            1 for s in self.shipped if s in self.migration and self.migration[s] is None
        )
        resolution = (relinked + explained) / len(self.shipped)
        self.assertGreaterEqual(resolution, MIN_RESOLUTION)

    def test_relinked_targets_all_exist(self):
        """A map entry pointing at a nonexistent chunk would orphan the save
        while appearing to have worked."""
        valid = set(self.ids)
        for old, new in self.migration.items():
            if new is not None:
                self.assertIn(new, valid, f"{old} -> {new} is not a real chunk")


if __name__ == "__main__":
    unittest.main()
