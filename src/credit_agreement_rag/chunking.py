"""Fixed-size word windows over a parsed document, with a header line for embedding."""

from __future__ import annotations

from dataclasses import dataclass

from credit_agreement_rag.models import Chunk, ParsedDocument
from credit_agreement_rag.textnorm import normalize

BOUNDARY_SLACK = 0.20  # prefer a block boundary within 20% of the target size


@dataclass(frozen=True)
class _Word:
    text: str
    block: int  # index into doc.blocks


def make_header(title: str, doc_date: str, section_label: str | None) -> str:
    return f"[{title} | {doc_date} | {section_label or '-'}]"


class FixedWindowChunker:
    """Chunks of about `words` words with `overlap` words shared between neighbours."""

    def __init__(self, words: int = 400, overlap: int = 60) -> None:
        if not 0 <= overlap < words:
            raise ValueError("overlap must be at least 0 and smaller than the chunk size")
        self.words = words
        self.overlap = overlap

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        words = [_Word(w, i) for i, block in enumerate(doc.blocks) for w in block.text.split()]
        if not words:
            return []
        # Word indices where a new block starts, i.e. clean places to end a chunk.
        boundaries = [i for i in range(1, len(words)) if words[i].block != words[i - 1].block]
        chunks: list[Chunk] = []
        start = 0
        while True:
            end = self._end(start, len(words), boundaries)
            chunks.append(self._make(doc, words[start:end], len(chunks)))
            if end >= len(words):
                return chunks
            start = end - self.overlap

    def _end(self, start: int, n: int, boundaries: list[int]) -> int:
        target = start + self.words
        if target >= n:
            return n
        slack = int(self.words * BOUNDARY_SLACK)
        lo, hi = max(target - slack, start + self.overlap + 1), min(target + slack, n)
        near = [b for b in boundaries if lo <= b <= hi]
        if near:
            return min(near, key=lambda b: (abs(b - target), b))
        return target

    def _make(self, doc: ParsedDocument, words: list[_Word], index: int) -> Chunk:
        lines: list[list[str]] = []
        last_block = -1
        for w in words:
            if w.block != last_block:
                lines.append([])
                last_block = w.block
            lines[-1].append(w.text)
        text = "\n".join(" ".join(line) for line in lines)
        first = doc.blocks[words[0].block]
        label = first.section_label
        return Chunk(
            chunk_id=f"{doc.doc_id}:{index:05d}",
            doc_id=doc.doc_id,
            title=doc.title,
            doc_date=doc.doc_date,
            section_label=label,
            header=make_header(doc.title, doc.doc_date.isoformat(), label),
            text=text,
            search_text=normalize(text),
            first_block=first.order,
            last_block=doc.blocks[words[-1].block].order,
        )
