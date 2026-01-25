#!/usr/bin/env python3
"""
Ingest XHTML files from bahai.org into paragraphs.json format.

Combines short paragraphs while preserving first paragraph's anchor ID
for deep linking support.

Usage:
    python ingest_xhtml.py
    python ingest_xhtml.py --input-dir data/xhtml --output paragraphs.json
"""

import argparse
import json
from pathlib import Path

from scraper.xhtml_parser import XHTMLParser, ParsedParagraph, ParsedWork

# Minimum words per chunk (same as original ingest.py)
MIN_WORDS = 100

# Default paths
DEFAULT_INPUT_DIR = Path("data/xhtml")
DEFAULT_OUTPUT_FILE = Path("paragraphs.json")


def combine_paragraphs(
    paragraphs: list[ParsedParagraph],
    min_words: int = MIN_WORDS,
) -> list[tuple[str, str | None, list[int]]]:
    """
    Combine short paragraphs into larger chunks.

    CRITICAL: Use FIRST paragraph's anchor_id so link points to beginning of chunk.

    Args:
        paragraphs: List of parsed paragraphs
        min_words: Minimum words per chunk

    Returns:
        List of (text, first_anchor_id, combined_orders)
    """
    if not paragraphs:
        return []

    combined = []
    i = 0

    while i < len(paragraphs):
        current_text = paragraphs[i].text
        first_anchor = paragraphs[i].anchor_id  # Preserve first anchor
        combined_orders = [paragraphs[i].order]

        # Combine with following paragraphs if too short
        while len(current_text.split()) < min_words and i + 1 < len(paragraphs):
            i += 1
            current_text += " " + paragraphs[i].text
            combined_orders.append(paragraphs[i].order)

        combined.append((current_text, first_anchor, combined_orders))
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
    combined = combine_paragraphs(work.paragraphs)
    records = []

    for text, anchor_id, orders in combined:
        # Create document ID based on order range
        if len(orders) == 1:
            doc_id = f"{work.work_id}_para_{orders[0]}"
        else:
            doc_id = f"{work.work_id}_para_{orders[0]}-{orders[-1]}"

        records.append({
            "document_id": doc_id,
            "text": text,
            "source_file": work.work_id,
            "work_path": work.work_path,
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
    Export all paragraphs from XHTML files to JSON.

    Args:
        input_dir: Directory containing XHTML files
        output_file: Output JSON file path

    Returns:
        List of all paragraph records
    """
    parser = XHTMLParser(input_dir)
    all_paragraphs = []

    files = list(parser.discover_files())
    print(f"Found {len(files)} XHTML files in {input_dir}")

    for i, xhtml_file in enumerate(files):
        try:
            work = parser.parse_file(xhtml_file)
            records = process_work(work)
            all_paragraphs.extend(records)

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(files)} files ({len(all_paragraphs)} paragraphs)")

        except Exception as e:
            print(f"  Error processing {xhtml_file}: {e}")
            continue

    print(f"\nTotal: {len(all_paragraphs)} paragraphs from {len(files)} works")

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
        url = f"https://www.bahai.org/library/{sample['work_path']}#{sample['anchor_id']}"
        print(f"\nSample URL: {url}")
        print(f"  Text: {sample['text'][:100]}...")

    return all_paragraphs


def main():
    parser = argparse.ArgumentParser(
        description="Ingest XHTML files into paragraphs.json format"
    )
    parser.add_argument(
        "--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
        help="Directory containing XHTML files"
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
