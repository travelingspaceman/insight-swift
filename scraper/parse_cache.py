"""
Cache the HTML -> ParsedWork step.

Parsing 667 section files with BeautifulSoup/lxml takes 1-3 minutes, which is
fine once but ruinous when iterating on the classifier or the chunker. The parse
is a pure function of the HTML bytes, so it caches cleanly.

The cache key is the SHA-256 of each file's bytes, so re-running the scraper and
picking up changed HTML invalidates only the files that actually changed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .xhtml_parser import ParsedParagraph, ParsedWork, SectionParser

DEFAULT_CACHE = Path("data/corpus/parse_cache.json")


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _work_to_dict(work: ParsedWork, section_num: int) -> dict:
    return {
        "work_id": work.work_id,
        "title": work.title,
        "author": work.author,
        "work_path": work.work_path,
        "section_num": section_num,
        "paragraphs": [
            {"text": p.text, "anchor_id": p.anchor_id,
             "section_num": p.section_num, "order": p.order}
            for p in work.paragraphs
        ],
    }


def _dict_to_work(d: dict) -> ParsedWork:
    return ParsedWork(
        work_id=d["work_id"],
        title=d["title"],
        author=d["author"],
        work_path=d["work_path"],
        paragraphs=[
            ParsedParagraph(
                text=p["text"], anchor_id=p["anchor_id"],
                section_num=p["section_num"], order=p["order"],
            )
            for p in d["paragraphs"]
        ],
    )


def load_sections(
    input_dir: Path = Path("data/sections"),
    cache_path: Path = DEFAULT_CACHE,
    *,
    refresh: bool = False,
    verbose: bool = True,
) -> list[ParsedWork]:
    """
    Return one ParsedWork per section file, parsing only files whose bytes have
    changed since the cache was written.

    Each returned ParsedWork holds a single section's paragraphs; callers merge
    sections into whole works themselves (as ingest_xhtml does), because the
    chunker needs to see sections separately to avoid merging across them.
    """
    cache: dict[str, dict] = {}
    if cache_path.exists() and not refresh:
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cache = {}

    parser = SectionParser(input_dir)
    files = sorted(parser.discover_files(), key=lambda t: (str(t[0])))
    out: list[ParsedWork] = []
    hits = misses = errors = 0
    fresh: dict[str, dict] = {}

    for path, section_num in files:
        key = f"{path}:{_file_digest(path)}"
        entry = cache.get(key)
        if entry is None:
            try:
                work = parser.parse_section(path, section_num)
            except Exception as exc:  # noqa: BLE001 - a bad file must not abort the build
                if verbose:
                    print(f"  parse error {path}: {exc}")
                errors += 1
                continue
            entry = _work_to_dict(work, section_num)
            misses += 1
        else:
            hits += 1
        fresh[key] = entry
        out.append(_dict_to_work(entry))

    if misses or len(fresh) != len(cache):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(fresh), encoding="utf-8")

    if verbose:
        total = sum(len(w.paragraphs) for w in out)
        print(
            f"parsed {len(out)} sections ({hits} cached, {misses} parsed, "
            f"{errors} errors) -> {total} source paragraphs"
        )
    return out
