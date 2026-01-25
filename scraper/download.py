#!/usr/bin/env python3
"""
Download XHTML files from bahai.org/library.

Usage:
    python -m scraper.download
    python -m scraper.download --dry-run
    python -m scraper.download --output-dir data/xhtml
"""

import asyncio
import re
from datetime import datetime
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

# Constants
BASE_URL = "https://www.bahai.org"
REQUEST_DELAY = 0.2  # Be respectful to the server
REQUEST_TIMEOUT = 30.0
USER_AGENT = "InsightSwift/1.0 (Bahai Writings Semantic Search)"

# Default output directory
DEFAULT_OUTPUT_DIR = Path("data/xhtml")

# Library sections to scan
SECTIONS = [
    "authoritative-texts/bahaullah",
    "authoritative-texts/the-bab",
    "authoritative-texts/abdul-baha",
    "authoritative-texts/shoghi-effendi",
    "authoritative-texts/compilations",
    "authoritative-texts/prayers",
    "authoritative-texts/the-universal-house-of-justice",
]


async def discover_texts_in_section(client: httpx.AsyncClient, section_path: str) -> list[dict]:
    """Discover all texts in a library section."""
    url = f"{BASE_URL}/library/{section_path}/"
    print(f"  Scanning {section_path}...")

    try:
        response = await client.get(url)
        response.raise_for_status()
    except httpx.HTTPError as e:
        print(f"    Error fetching {url}: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    texts = []

    pattern = re.compile(rf"/library/{section_path}/([^/\"]+)/")
    for link in soup.find_all("a", href=pattern):
        href = link.get("href", "")
        match = pattern.search(href)
        if match:
            text_slug = match.group(1)
            text_path = f"{section_path}/{text_slug}"
            xhtml_url = f"/library/{text_path}/{text_slug}.xhtml"
            texts.append({"path": text_path, "slug": text_slug, "xhtml_url": xhtml_url})

    # Deduplicate
    seen = set()
    unique_texts = []
    for t in texts:
        if t["path"] not in seen:
            seen.add(t["path"])
            unique_texts.append(t)

    print(f"    Found {len(unique_texts)} texts")
    return unique_texts


async def check_message_exists(client: httpx.AsyncClient, msg_id: str) -> str | None:
    """Check if a UHJ message exists."""
    url = f"{BASE_URL}/library/authoritative-texts/the-universal-house-of-justice/messages/{msg_id}/{msg_id}.xhtml"
    try:
        response = await client.head(url, timeout=5.0)
        return msg_id if response.status_code == 200 else None
    except httpx.HTTPError:
        return None


async def discover_uhj_messages(client: httpx.AsyncClient) -> list[dict]:
    """Discover all UHJ messages by crawling and probing."""
    print("  Discovering UHJ messages...")
    messages: set[str] = set()

    base_url = f"{BASE_URL}/library/authoritative-texts/the-universal-house-of-justice/messages/"
    message_pattern = re.compile(r"/messages/(\d{8}_\d{3})/?")

    # Scan main messages page
    try:
        response = await client.get(base_url)
        response.raise_for_status()
        for match in message_pattern.finditer(response.text):
            messages.add(match.group(1))
        print(f"    Found {len(messages)} on main page")
    except httpx.HTTPError as e:
        print(f"    Error fetching messages index: {e}")

    # Scan year-specific pages
    current_year = datetime.now().year
    print(f"    Scanning year indices (1963-{current_year})...")

    for year in range(1963, current_year + 1):
        year_url = f"{base_url}?year={year}"
        try:
            response = await client.get(year_url, timeout=10.0)
            if response.status_code == 200:
                for match in message_pattern.finditer(response.text):
                    messages.add(match.group(1))
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.05)

    print(f"    Found {len(messages)} after year scan")

    # Probe common date patterns (Bahá'í holy days and important dates)
    print("    Probing common message dates...")
    key_dates = [
        (1, 1), (1, 2), (3, 21), (4, 21), (4, 28), (5, 23), (5, 29),
        (7, 9), (10, 20), (11, 12), (11, 26), (12, 28),
    ]
    candidates = []
    for year in range(1963, current_year + 1):
        for month, day in key_dates:
            for seq in range(1, 4):
                msg_id = f"{year:04d}{month:02d}{day:02d}_{seq:03d}"
                if msg_id not in messages:
                    candidates.append(msg_id)

    # Check candidates in parallel batches
    batch_size = 50
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        tasks = [check_message_exists(client, msg_id) for msg_id in batch]
        results = await asyncio.gather(*tasks)
        for result in results:
            if result:
                messages.add(result)

    print(f"    Found {len(messages)} UHJ messages total")

    return [
        {
            "path": f"authoritative-texts/the-universal-house-of-justice/messages/{msg_id}",
            "slug": msg_id,
            "xhtml_url": f"/library/authoritative-texts/the-universal-house-of-justice/messages/{msg_id}/{msg_id}.xhtml",
        }
        for msg_id in sorted(messages)
    ]


async def discover_all_urls(client: httpx.AsyncClient) -> list[dict]:
    """Discover all XHTML URLs by crawling the library."""
    print("Discovering library structure...")
    all_texts = []

    for section in SECTIONS:
        texts = await discover_texts_in_section(client, section)
        # Exclude messages from general section scan (handled separately)
        texts = [t for t in texts if "messages" not in t["path"]]
        all_texts.extend(texts)
        await asyncio.sleep(REQUEST_DELAY)

    # Discover UHJ messages separately
    uhj_messages = await discover_uhj_messages(client)
    all_texts.extend(uhj_messages)

    print(f"\nDiscovered {len(all_texts)} total URLs")
    return all_texts


async def download_file(client: httpx.AsyncClient, text_info: dict, output_dir: Path, dry_run: bool = False) -> bool:
    """Download a single XHTML file."""
    url = f"{BASE_URL}{text_info['xhtml_url']}"
    relative_path = text_info['xhtml_url'].lstrip('/')
    output_path = output_dir / relative_path

    if dry_run:
        print(f"  Would download: {relative_path}")
        return True

    if output_path.exists():
        return True  # Already cached

    try:
        response = await client.get(url)
        if response.status_code == 404:
            print(f"  Not found: {url}")
            return False
        response.raise_for_status()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.content)
        return True
    except httpx.HTTPError as e:
        print(f"  Error downloading {url}: {e}")
        return False


async def download_all(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dry_run: bool = False,
    discover: bool = True,
) -> int:
    """
    Download all XHTML files from bahai.org.

    Args:
        output_dir: Directory to save XHTML files
        dry_run: If True, only print what would be downloaded
        discover: If True, discover URLs first (otherwise use cached list)

    Returns:
        Number of files downloaded
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    ) as client:
        if discover:
            texts = await discover_all_urls(client)
        else:
            # Could load from a cached URL list here
            texts = await discover_all_urls(client)

        print(f"\nDownloading {len(texts)} files to {output_dir}...")
        downloaded = 0
        skipped = 0
        failed = 0

        for i, text in enumerate(texts):
            output_path = output_dir / text['xhtml_url'].lstrip('/')
            if output_path.exists():
                skipped += 1
                continue

            success = await download_file(client, text, output_dir, dry_run)
            if success:
                downloaded += 1
            else:
                failed += 1

            # Progress update every 10 files
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{len(texts)} (downloaded: {downloaded}, skipped: {skipped}, failed: {failed})")

            await asyncio.sleep(REQUEST_DELAY)

        print(f"\nComplete! Downloaded: {downloaded}, Skipped (cached): {skipped}, Failed: {failed}")
        return downloaded


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download XHTML files from bahai.org")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                       help="Output directory for XHTML files")
    parser.add_argument("--dry-run", action="store_true",
                       help="Print what would be downloaded without downloading")
    args = parser.parse_args()

    asyncio.run(download_all(output_dir=args.output_dir, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
