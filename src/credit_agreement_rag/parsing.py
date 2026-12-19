"""HTML filing to text blocks.

v1 is deliberately naive: it keeps every visible word, including struck (deleted) redline
text, so the baseline measures what the redline trap costs. Only scripts, styles and hidden
elements are dropped.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from credit_agreement_rag.models import Block, ManifestEntry, ParsedDocument
from credit_agreement_rag.textnorm import normalize

_DROP_TAGS = frozenset({"script", "style", "head", "title", "meta", "link", "noscript"})
_LEAF_BLOCKS = frozenset({"p", "li", "h1", "h2", "h3", "h4", "h5", "h6"})
_CONTAINERS = frozenset(
    {
        "html",
        "body",
        "div",
        "section",
        "article",
        "center",
        "blockquote",
        "ul",
        "ol",
        "dl",
        "dd",
        "dt",
        "td",
        "th",
        "tbody",
        "thead",
        "tfoot",
        "form",
        "pre",
        "main",
    }
)
_BLOCK_TAGS = _LEAF_BLOCKS | _CONTAINERS | {"table", "tr", "hr"}
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_BR = "\x00"  # stands in for <br> until whitespace is collapsed
_SPACES = re.compile(r"[^\S\x00]+")

# Lines that start a new section. Only used to label blocks for citations.
_SECTION_PATTERNS = (
    re.compile(r"^ARTICLE\s+[IVXLC]+\b.*", re.IGNORECASE),
    re.compile(r"^Section\s+\d+(?:\.\d+)*\b.*", re.IGNORECASE),
    re.compile(r"^\d+\.\d+(?:\.\d+)*\.?\s+[A-Z\[].*"),
    re.compile(r"^\d{1,2}\.\s+[A-Z][^.]{2,80}\..*"),  # amendment sections: "3. Conditions."
    re.compile(r"^Recital\s+[A-Z]\b.*", re.IGNORECASE),
    re.compile(r"^Exhibit\s+[A-Z]\b.*", re.IGNORECASE),
)
_DEFINITIONS_SECTION = re.compile(r"^(?:Section\s+)?1\.2\b", re.IGNORECASE)
_DEFINED_TERM = re.compile(r'^["\u201c]([^"\u201d]{1,120})["\u201d]\s+(?:shall\s+mean|means)\b')
_LABEL_MAX = 80


def _is_hidden(tag: Tag) -> bool:
    if tag.has_attr("hidden"):
        return True
    style = tag.get("style")
    return isinstance(style, str) and bool(_HIDDEN_STYLE.search(style))


def _clean(raw: str) -> str:
    """Collapse source whitespace, keep <br> as a newline."""
    lines = [_SPACES.sub(" ", part).strip() for part in raw.split(_BR)]
    return "\n".join(line for line in lines if line)


def _inline_text(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    return node.get_text("")


def section_heading(text: str) -> str | None:
    """The section label a block starts, or None. "7.12 Fiscal Year and ... Change its" →
    "7.12 Fiscal Year and Accounting Changes"."""
    first_line = text.split("\n", 1)[0].strip()
    for pattern in _SECTION_PATTERNS:
        if pattern.match(first_line):
            label = first_line
            # Cut a run-in heading at its first sentence end: "7.12 Title. Body ..."
            m = re.match(r"^(\S+\s+.+?\.)\s+[A-Z(]", label)
            if m and len(m.group(1)) <= _LABEL_MAX:
                label = m.group(1).rstrip(".")
            return label[:_LABEL_MAX].rstrip(" .:;")
    return None


class HtmlParser:
    """Parser that emits one block per paragraph, list item, heading or table row."""

    def parse(self, entry: ManifestEntry, html: bytes) -> ParsedDocument:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup.find_all(_DROP_TAGS):
            tag.decompose()
        for tag in soup.find_all(_is_hidden):
            tag.decompose()
        for br in soup.find_all("br"):
            br.replace_with(_BR)

        texts: list[str] = []
        root = soup.body or soup
        self._walk(root, texts)
        return ParsedDocument(
            doc_id=entry.id,
            title=entry.title,
            doc_date=entry.doc_date,
            blocks=self._label(texts),
        )

    def _walk(self, el: Tag, out: list[str]) -> None:
        buffer: list[str] = []

        def flush() -> None:
            text = _clean("".join(buffer))
            if text:
                out.append(text)
            buffer.clear()

        for child in el.children:
            if isinstance(child, NavigableString):
                if child.__class__ is NavigableString:  # skip comments, CDATA, doctypes
                    buffer.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            if child.name not in _BLOCK_TAGS and not child.find(_BLOCK_TAGS):
                buffer.append(_inline_text(child))
                continue
            flush()
            if child.name == "tr":
                self._row(child, out)
            elif child.name in _LEAF_BLOCKS and not child.find(_BLOCK_TAGS - {"li"}):
                text = _clean(child.get_text(""))
                if text:
                    out.append(text)
            elif child.name != "hr":
                self._walk(child, out)
        flush()

    def _row(self, tr: Tag, out: list[str]) -> None:
        cells = [
            _clean(cell.get_text(" ")).replace("\n", " ") for cell in tr.find_all(["td", "th"])
        ]
        cells = [c for c in cells if c]
        if cells:
            out.append(" | ".join(cells))

    def _label(self, texts: list[str]) -> list[Block]:
        blocks: list[Block] = []
        section: str | None = None
        definition: str | None = None
        for order, text in enumerate(texts):
            heading = section_heading(text)
            if heading is not None:
                section, definition = heading, None
            elif section is not None and _DEFINITIONS_SECTION.match(section):
                m = _DEFINED_TERM.match(normalize(text))
                if m:
                    definition = m.group(1).strip()
            label = section
            if definition is not None and section is not None:
                label = f'{section}, definition of "{definition}"'
            blocks.append(
                Block(text=text, search_text=normalize(text), section_label=label, order=order)
            )
        return blocks
