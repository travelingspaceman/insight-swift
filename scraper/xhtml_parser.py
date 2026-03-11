"""
Parser for HTML section pages from the Bahá'í Reference Library.

Extracts paragraphs with anchor IDs and section numbers for deep linking.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup, NavigableString, Tag


# Map directory names to normalized author names
AUTHOR_DIR_MAP: dict[str, str] = {
    "bahaullah": "Bahá'u'lláh",
    "abdul-baha": "'Abdu'l-Bahá",
    "the-bab": "The Báb",
    "shoghi-effendi": "Shoghi Effendi",
    "the-universal-house-of-justice": "Universal House of Justice",
    "compilations": "Compilations",
    "prayers": "Compilations",
}

# Map author strings found in HTML to normalized names
AUTHOR_MAP: dict[str, str] = {
    "Bahá'u'lláh": "Bahá'u'lláh",
    "Baha'u'llah": "Bahá'u'lláh",
    "'Abdu'l‑Bahá": "'Abdu'l-Bahá",
    "'Abdu'l-Bahá": "'Abdu'l-Bahá",
    "Abdul-Baha": "'Abdu'l-Bahá",
    "The Báb": "The Báb",
    "Shoghi Effendi": "Shoghi Effendi",
    "The Universal House of Justice": "Universal House of Justice",
    "Universal House of Justice": "Universal House of Justice",
}


@dataclass
class ParsedParagraph:
    """A parsed paragraph with optional anchor ID and section number."""
    text: str
    anchor_id: str | None
    section_num: int
    order: int


@dataclass
class ParsedWork:
    """A parsed work containing metadata and paragraphs."""
    work_id: str
    title: str
    author: str
    work_path: str  # Path relative to /library/ for URL construction
    paragraphs: list[ParsedParagraph]


class SectionParser:
    """Parse HTML section pages from the Bahá'í Reference Library."""

    def __init__(self, base_dir: Path | None = None):
        """
        Initialize the parser.

        Args:
            base_dir: Base directory containing section HTML files (for discover_files)
        """
        self.base_dir = base_dir

    def discover_files(self) -> Iterator[tuple[Path, int]]:
        """
        Discover all HTML section files in the base directory.

        Yields:
            Tuple of (file_path, section_number)
        """
        if self.base_dir is None:
            raise ValueError("base_dir must be set to discover files")

        for html_file in self.base_dir.rglob("*.html"):
            # Extract section number from filename (e.g., "14.html" -> 14)
            try:
                section_num = int(html_file.stem)
                yield html_file, section_num
            except ValueError:
                continue

    def parse_section(self, file_path: Path, section_num: int) -> ParsedWork:
        """
        Parse an HTML section file into structured data.

        Args:
            file_path: Path to the HTML file
            section_num: The section number (from URL/filename)

        Returns:
            ParsedWork containing metadata and paragraphs
        """
        html = file_path.read_text(encoding="utf-8")
        soup = BeautifulSoup(html, "lxml")

        # Extract metadata
        work_id = self._extract_work_id(soup, file_path)
        title = self._extract_title(soup)
        author = self._extract_author(soup, file_path)
        work_path = self._extract_work_path(file_path)

        # Extract paragraphs
        paragraphs = self._extract_paragraphs(soup, section_num)

        return ParsedWork(
            work_id=work_id,
            title=title,
            author=author,
            work_path=work_path,
            paragraphs=paragraphs,
        )

    def _extract_work_id(self, soup: BeautifulSoup, file_path: Path) -> str:
        """Extract work ID from meta tag or path."""
        meta = soup.find("meta", attrs={"name": "document-id"})
        if meta and meta.get("content"):
            return meta["content"]
        # Use parent directory name as work ID
        return file_path.parent.name

    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract title from the document."""
        # Try <title> tag first
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
            # Remove " | Bahá'í Reference Library" suffix if present
            if " | " in title:
                title = title.split(" | ")[0].strip()
            return title

        # Try <h1 class="g">
        h1 = soup.find("h1", class_="g")
        if h1:
            return h1.get_text(strip=True)

        return "Untitled"

    def _extract_author(self, soup: BeautifulSoup, file_path: Path) -> str:
        """Extract author from meta tag or directory structure."""
        # Try meta tag first
        meta = soup.find("meta", attrs={"name": "author"})
        if meta and meta.get("content"):
            author_str = meta["content"]
            for pattern, author_type in AUTHOR_MAP.items():
                if pattern.lower() in author_str.lower():
                    return author_type

        # Fall back to directory structure
        parts = file_path.parts
        for part in parts:
            if part in AUTHOR_DIR_MAP:
                return AUTHOR_DIR_MAP[part]

        return "Other"

    def _extract_work_path(self, file_path: Path) -> str:
        """
        Extract the work path relative to /library/ for URL construction.

        E.g., for file at data/sections/library/authoritative-texts/bahaullah/gems-divine-mysteries/2.html
        returns: authoritative-texts/bahaullah/gems-divine-mysteries
        """
        parts = file_path.parts
        try:
            # Find 'library' in path and take everything after it (except filename)
            lib_idx = parts.index("library")
            path_parts = parts[lib_idx + 1:-1]  # Exclude 'library' and filename
            return "/".join(path_parts)
        except ValueError:
            # If 'library' not in path, use parent directory name
            return file_path.parent.name

    def _extract_paragraphs(self, soup: BeautifulSoup, section_num: int) -> list[ParsedParagraph]:
        """Extract paragraphs with anchor IDs from the document."""
        paragraphs = []
        order = 0

        # Find main content area
        body = soup.find("body")
        if not body:
            return paragraphs

        content_div = body.find("div", class_="b")
        if not content_div:
            content_div = body

        # Find all paragraph elements
        for elem in content_div.find_all("p"):
            if not isinstance(elem, Tag):
                continue

            # Skip navigation elements
            if elem.find_parent("nav"):
                continue
            if elem.find_parent(class_="gc"):  # TOC class
                continue

            # Skip metadata paragraphs (author line, etc.)
            classes = elem.get("class", [])
            if "re" in classes or "se" in classes:
                continue

            text = self._clean_text(elem)
            if len(text) < 10:  # Skip very short text
                continue

            # Extract anchor ID if present
            # Try "brl-location" class (HTML section pages) or "sf" class (XHTML files)
            anchor = elem.find("a", class_="brl-location") or elem.find("a", class_="sf")
            anchor_id = anchor.get("id") if anchor else None

            paragraphs.append(ParsedParagraph(
                text=text,
                anchor_id=anchor_id,
                section_num=section_num,
                order=order,
            ))
            order += 1

        return paragraphs

    def _clean_text(self, elem: Tag) -> str:
        """Clean and normalize paragraph text."""
        # Manually collect text nodes, skipping location anchor markers.
        # Using get_text(separator=" ") would insert spaces at every inline
        # element boundary, breaking words like "Ba<u>gh</u>dád" → "Ba gh dád"
        # and including the paragraph number text from <a class="brl-location">.
        parts = []
        for node in elem.descendants:
            if not isinstance(node, NavigableString):
                continue
            # Walk ancestors to detect elements whose text should be skipped
            skip = False
            for ancestor in node.parents:
                if ancestor is elem:
                    break
                if not isinstance(ancestor, Tag):
                    continue
                classes = ancestor.get("class", [])
                # Skip paragraph number anchors and location markers
                if ancestor.name == "a" and (
                    "brl-location" in classes
                    or "brl-pnum" in classes
                    or "sf" in classes
                ):
                    skip = True
                    break
                # Skip footnote superscripts (e.g. <sup class="brl-note brl-footnote">)
                if ancestor.name == "sup" and "brl-note" in classes:
                    skip = True
                    break
            if skip:
                continue
            parts.append(str(node))

        text = "".join(parts)
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        return text.strip()


def parse_all_sections(sections_dir: Path) -> dict[str, ParsedWork]:
    """
    Parse all HTML section files in a directory.

    Combines paragraphs from all sections of each work.

    Args:
        sections_dir: Directory containing section HTML files

    Returns:
        Dictionary mapping work_id to ParsedWork with all paragraphs
    """
    parser = SectionParser(sections_dir)
    works: dict[str, ParsedWork] = {}

    for file_path, section_num in parser.discover_files():
        try:
            section = parser.parse_section(file_path, section_num)

            if section.work_id in works:
                # Add paragraphs to existing work
                works[section.work_id].paragraphs.extend(section.paragraphs)
            else:
                # New work
                works[section.work_id] = section

        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            continue

    return works


# Keep XHTMLParser as alias for backward compatibility
XHTMLParser = SectionParser
