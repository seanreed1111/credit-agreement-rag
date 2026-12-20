"""Text normalization shared by the download check, the parser and the eval's exact-match scores."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

_QUOTES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
        "\u200b": "",
    }
)
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Straight quotes, ordinary spaces, collapsed whitespace. Case is kept."""
    return _SPACE.sub(" ", text.translate(_QUOTES)).strip()


def match_key(text: str) -> str:
    """Lowercased normalize(), for case-insensitive exact substring checks."""
    return normalize(text).lower()


def contains(haystack: str, needle: str) -> bool:
    """True when needle appears in haystack, ignoring case, quote style and whitespace."""
    key = match_key(needle)
    return bool(key) and key in match_key(haystack)


def html_visible_text(html: bytes) -> str:
    """All text in an HTML document, without scripts and styles. Used for sanity checks."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ")
