"""FixedWindowChunker: sizes, overlap, boundaries, ids and headers."""

import itertools
from datetime import date

import pytest

from credit_agreement_rag.chunking import FixedWindowChunker, make_header
from credit_agreement_rag.models import Block, ParsedDocument


def _doc(block_word_counts: list[int], doc_id: str = "a16") -> ParsedDocument:
    blocks = []
    n = 0
    for order, count in enumerate(block_word_counts):
        words = [f"w{n + i}" for i in range(count)]
        n += count
        text = " ".join(words)
        blocks.append(
            Block(text=text, search_text=text, section_label=f"Section {order}", order=order)
        )
    return ParsedDocument(
        doc_id=doc_id, title="Sixteenth Amendment", doc_date=date(2026, 6, 1), blocks=blocks
    )


def _words(chunk_text: str) -> list[str]:
    return chunk_text.split()


def test_empty_document_has_no_chunks() -> None:
    doc = ParsedDocument(doc_id="x", title="t", doc_date=date(2026, 1, 1), blocks=[])
    assert FixedWindowChunker().chunk(doc) == []


def test_short_document_is_one_chunk() -> None:
    chunks = FixedWindowChunker().chunk(_doc([50, 30]))
    assert len(chunks) == 1
    assert chunks[0].text == "\n".join(
        [" ".join(f"w{i}" for i in range(50)), " ".join(f"w{i}" for i in range(50, 80))]
    )
    assert (chunks[0].first_block, chunks[0].last_block) == (0, 1)


def test_cuts_at_word_boundary_when_no_block_boundary_is_near() -> None:
    chunks = FixedWindowChunker(400, 60).chunk(_doc([1000]))
    sizes = [len(_words(c.text)) for c in chunks]
    assert sizes[0] == 400
    assert all(s <= 400 for s in sizes)
    # every chunk after the first starts 60 words before the previous one ended
    for prev, cur in itertools.pairwise(chunks):
        assert _words(prev.text)[-60:] == _words(cur.text)[:60]
    covered = {w for c in chunks for w in _words(c.text)}
    assert covered == {f"w{i}" for i in range(1000)}


def test_prefers_block_boundary_within_20_percent() -> None:
    # a block ends at word 350 (within 320..480) and another at 700
    chunks = FixedWindowChunker(400, 60).chunk(_doc([350, 350, 300]))
    assert len(_words(chunks[0].text)) == 350
    assert chunks[0].last_block == 0
    assert _words(chunks[1].text)[0] == "w290"  # 350 - 60 overlap


def test_ignores_boundary_outside_slack() -> None:
    chunks = FixedWindowChunker(400, 60).chunk(_doc([100, 900]))
    assert len(_words(chunks[0].text)) == 400


def test_ids_are_deterministic_and_zero_padded() -> None:
    a = FixedWindowChunker().chunk(_doc([1500]))
    b = FixedWindowChunker().chunk(_doc([1500]))
    assert [c.chunk_id for c in a] == [f"a16:{i:05d}" for i in range(len(a))]
    assert a == b


def test_header_and_embed_text() -> None:
    chunk = FixedWindowChunker().chunk(_doc([10]))[0]
    assert chunk.header == "[Sixteenth Amendment | 2026-06-01 | Section 0]"
    assert chunk.embed_text.startswith(chunk.header + "\n")
    assert make_header("T", "2021-08-05", None) == "[T | 2021-08-05 | -]"


def test_header_uses_section_at_chunk_start() -> None:
    chunks = FixedWindowChunker(400, 60).chunk(_doc([350, 350, 300]))
    assert chunks[1].section_label == "Section 0"  # starts inside block 0's overlap
    assert chunks[2].section_label == "Section 1"


def test_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        FixedWindowChunker(100, 100)
