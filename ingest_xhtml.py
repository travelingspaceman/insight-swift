#!/usr/bin/env python3
"""
Ingest HTML section files from bahai.org into paragraphs.json format.

Combines short paragraphs while preserving first paragraph's anchor ID
and section number for deep linking support.

Usage:
    python ingest_xhtml.py
    python ingest_xhtml.py --input-dir data/sections --output paragraphs.json
"""

import argparse
import json
from pathlib import Path

from scraper.xhtml_parser import SectionParser, ParsedParagraph, ParsedWork

# Minimum words per chunk (same as original ingest.py)
MIN_WORDS = 50

# Boilerplate phrases that indicate website UI text, not content
BOILERPLATE_PHRASES = [
    "Please enter your search terms",
    "Copyright and terms of use",
]


def is_boilerplate(text: str) -> bool:
    return any(phrase in text for phrase in BOILERPLATE_PHRASES)

# Default paths
DEFAULT_INPUT_DIR = Path("data/sections")
DEFAULT_OUTPUT_FILE = Path("paragraphs.json")


def combine_paragraphs(
    paragraphs: list[ParsedParagraph],
    min_words: int = MIN_WORDS,
) -> list[tuple[str, str | None, int, list[int]]]:
    """
    Combine short paragraphs into larger chunks.

    CRITICAL: Use FIRST paragraph's anchor_id and section_num so link points to beginning of chunk.

    Args:
        paragraphs: List of parsed paragraphs
        min_words: Minimum words per chunk

    Returns:
        List of (text, first_anchor_id, first_section_num, combined_orders)
    """
    if not paragraphs:
        return []

    combined = []
    i = 0

    while i < len(paragraphs):
        current_text = paragraphs[i].text
        first_anchor = paragraphs[i].anchor_id  # Preserve first anchor
        first_section = paragraphs[i].section_num  # Preserve first section
        combined_orders = [paragraphs[i].order]

        # Combine with following paragraphs if too short
        # Only combine paragraphs from the same section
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


def process_work(work: ParsedWork) -> list[dict]:
    """
    Process a single work into paragraph records.

    Args:
        work: Parsed work containing paragraphs

    Returns:
        List of paragraph dictionaries ready for JSON export
    """
    # Sort paragraphs by section then order, filtering boilerplate
    sorted_paragraphs = sorted(
        (p for p in work.paragraphs if not is_boilerplate(p.text)),
        key=lambda p: (p.section_num, p.order)
    )

    combined = combine_paragraphs(sorted_paragraphs)
    records = []

    for text, anchor_id, section_num, orders in combined:
        # Create document ID based on section and order range
        if len(orders) == 1:
            doc_id = f"{work.work_id}_s{section_num}_p{orders[0]}"
        else:
            doc_id = f"{work.work_id}_s{section_num}_p{orders[0]}-{orders[-1]}"

        records.append({
            "document_id": doc_id,
            "text": text,
            "source_file": work.work_id,
            "work_path": work.work_path,
            "section_num": section_num,
            "paragraph_id": orders[0],
            "anchor_id": anchor_id,
            "author": work.author,
            "work_title": work.title,
        })

    return records


def export_paragraphs(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_file: Path = DEFAULT_OUTPUT_FILE,
) -> list[dict]:
    """
    Export all paragraphs from HTML section files to JSON.

    Args:
        input_dir: Directory containing section HTML files
        output_file: Output JSON file path

    Returns:
        List of all paragraph records
    """
    parser = SectionParser(input_dir)
    all_paragraphs = []

    # Group files by work
    works: dict[str, ParsedWork] = {}
    files = list(parser.discover_files())
    print(f"Found {len(files)} section files in {input_dir}")

    for i, (html_file, section_num) in enumerate(files):
        try:
            section = parser.parse_section(html_file, section_num)

            if section.work_id in works:
                # Add paragraphs to existing work
                works[section.work_id].paragraphs.extend(section.paragraphs)
            else:
                # New work
                works[section.work_id] = section

            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(files)} section files")

        except Exception as e:
            print(f"  Error processing {html_file}: {e}")
            continue

    print(f"\nFound {len(works)} unique works")

    # Process each work
    for work_id, work in works.items():
        records = process_work(work)
        all_paragraphs.extend(records)

    print(f"Total: {len(all_paragraphs)} paragraphs from {len(works)} works")

    # Save to JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_paragraphs, f, ensure_ascii=False, indent=2)

    print(f"Saved to {output_file}")

    # Print statistics
    authors = {}
    for p in all_paragraphs:
        author = p["author"]
        authors[author] = authors.get(author, 0) + 1

    print("\nParagraphs by author:")
    for author, count in sorted(authors.items(), key=lambda x: -x[1]):
        print(f"  {author}: {count}")

    # Print sample with anchor IDs
    with_anchors = [p for p in all_paragraphs if p.get("anchor_id")]
    print(f"\nParagraphs with anchor IDs: {len(with_anchors)} ({100*len(with_anchors)/len(all_paragraphs):.1f}%)")

    if with_anchors:
        sample = with_anchors[0]
        url = f"https://www.bahai.org/library/{sample['work_path']}/{sample['section_num']}#{sample['anchor_id']}"
        print(f"\nSample URL: {url}")
        print(f"  Text: {sample['text'][:100]}...")

    return all_paragraphs


def main():
    parser = argparse.ArgumentParser(
        description="Ingest HTML section files into paragraphs.json format"
    )
    parser.add_argument(
        "--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
        help="Directory containing section HTML files"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_FILE,
        help="Output JSON file"
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(f"Error: Input directory not found: {args.input_dir}")
        print("\nRun the downloader first:")
        print("  python -m scraper.download")
        return 1

    export_paragraphs(input_dir=args.input_dir, output_file=args.output)
    return 0


if __name__ == "__main__":
    exit(main())
