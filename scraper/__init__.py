"""Scraper package for downloading and parsing XHTML from bahai.org."""

from .download import download_all
from .xhtml_parser import XHTMLParser, ParsedParagraph, ParsedWork

__all__ = ["download_all", "XHTMLParser", "ParsedParagraph", "ParsedWork"]
