"""Embedders, the vector store and index building, with the HashEmbedder fake."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from credit_agreement_rag.chunking import FixedWindowChunker
from credit_agreement_rag.corpus import LockEntry, ManifestLock, save_lock, sha256_bytes
from credit_agreement_rag.embedding import (
    DOC_PREFIX,
    QUERY_PREFIX,
    FastEmbedEmbedder,
    HashEmbedder,
)
from credit_agreement_rag.models import Chunk, IndexMeta, ManifestEntry
from credit_agreement_rag.parsing import HtmlParser
from credit_agreement_rag.pipeline import CorpusError, build_index, index_meta, retrieve
from credit_agreement_rag.store import IndexMismatchError, IndexNotFoundError, NumpyVectorStore

FIXTURES = Path(__file__).parent / "fixtures"


def _chunk(i: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"base:{i:05d}",
        doc_id="base",
        title="T",
        doc_date=date(2021, 8, 5),
        section_label=None,
        header="[T | 2021-08-05 | -]",
        text=text,
        search_text=text,
        first_block=i,
        last_block=i,
    )


META = IndexMeta(
    embedding_model="hash-bow",
    dim=256,
    chunk_words=400,
    chunk_overlap_words=60,
    manifest_lock_sha256="0" * 64,
)


# --- embedders ------------------------------------------------------------------------


class RecordingModel:
    """Stands in for fastembed's TextEmbedding and records what it was asked to embed."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed(self, documents: Sequence[str], batch_size: int = 32):
        self.seen.extend(documents)
        for _ in documents:
            yield np.ones(768, dtype=np.float32)


async def test_fastembed_applies_nomic_task_prefixes() -> None:
    model = RecordingModel()
    embedder = FastEmbedEmbedder(model_factory=lambda name, cache: model)
    docs = await embedder.embed_documents(["chunk one", "chunk two"])
    query = await embedder.embed_query("What is the Maturity Date?")
    assert model.seen == [
        DOC_PREFIX + "chunk one",
        DOC_PREFIX + "chunk two",
        QUERY_PREFIX + "What is the Maturity Date?",
    ]
    assert DOC_PREFIX == "search_document: " and QUERY_PREFIX == "search_query: "
    assert docs.shape == (2, 768) and query.shape == (768,)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0)


def test_fastembed_rejects_unknown_model() -> None:
    with pytest.raises(ValueError):
        FastEmbedEmbedder("some/other-model")


async def test_hash_embedder_is_deterministic_and_word_sensitive() -> None:
    e = HashEmbedder()
    a, b, c = await e.embed_documents(
        ["maturity date september", "maturity date september", "minimum liquidity covenant"]
    )
    assert np.array_equal(a, b)
    q = await e.embed_query("When is the maturity date?")
    assert float(q @ a) > float(q @ c)


# --- vector store -----------------------------------------------------------------------


async def _store() -> NumpyVectorStore:
    e = HashEmbedder()
    texts = ["maturity date september 2028", "applicable margin percent", "fiscal year march"]
    store = NumpyVectorStore()
    await store.add([_chunk(i, t) for i, t in enumerate(texts)], await e.embed_documents(texts))
    return store


async def test_search_returns_top_k_in_score_order() -> None:
    store = await _store()
    q = await HashEmbedder().embed_query("applicable margin")
    hits = await store.search(q, 2)
    assert hits[0].chunk.chunk_id == "base:00001"
    assert len(hits) == 2 and hits[0].score >= hits[1].score
    assert len(await store.search(q, 10)) == 3


async def test_save_load_round_trip(tmp_path: Path) -> None:
    store = await _store()
    await store.save(tmp_path, META)
    loaded = NumpyVectorStore()
    await loaded.load(tmp_path, META)
    q = await HashEmbedder().embed_query("fiscal year")
    assert await loaded.search(q, 3) == await store.search(q, 3)
    assert json.loads((tmp_path / "index_meta.json").read_text())["dim"] == 256


async def test_load_refuses_meta_mismatch(tmp_path: Path) -> None:
    store = await _store()
    await store.save(tmp_path, META)
    other = META.model_copy(update={"chunk_words": 300})
    with pytest.raises(IndexMismatchError, match="re-run `cra index`") as exc:
        await NumpyVectorStore().load(tmp_path, other)
    assert "chunk_words" in str(exc.value)


async def test_load_without_index(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError):
        await NumpyVectorStore().load(tmp_path / "missing", META)


async def test_add_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        await NumpyVectorStore().add([_chunk(0, "x")], np.zeros((2, 4), dtype=np.float32))


# --- build_index --------------------------------------------------------------------------


def _corpus(tmp_path: Path) -> tuple[list[ManifestEntry], Path, Path]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    entries = []
    lock = ManifestLock()
    for doc_id, fixture in (("base", "agreement.htm"), ("a16", "redline.htm")):
        data = (FIXTURES / fixture).read_bytes()
        (raw_dir / f"{doc_id}.htm").write_bytes(data)
        entry = ManifestEntry(
            id=doc_id,
            title=doc_id.upper(),
            doc_date=date(2021, 8, 5) if doc_id == "base" else date(2026, 6, 1),
            accession="0000709283-21-000041",
            filename=fixture,
            expect_text="x",
        )
        entries.append(entry)
        lock.documents[doc_id] = LockEntry(
            filename=fixture,
            url=entry.url,
            sha256=sha256_bytes(data),
            bytes=len(data),
            fetched_at="2026-12-19T00:00:00+00:00",
        )
    lock_path = tmp_path / "manifest.lock.json"
    save_lock(lock, lock_path)
    return entries, raw_dir, lock_path


async def _build(tmp_path: Path, entries, raw_dir: Path, lock_path: Path):
    return await build_index(
        entries,
        parser=HtmlParser(),
        chunker=FixedWindowChunker(40, 10),
        embedder=HashEmbedder(),
        store=NumpyVectorStore(),
        raw_dir=raw_dir,
        index_dir=tmp_path / "index",
        lock_path=lock_path,
        chunk_words=40,
        chunk_overlap_words=10,
    )


async def test_build_index_then_retrieve(tmp_path: Path) -> None:
    entries, raw_dir, lock_path = _corpus(tmp_path)
    stats = await _build(tmp_path, entries, raw_dir, lock_path)
    assert [d.doc_id for d in stats.docs] == ["base", "a16"]
    assert stats.total_chunks >= 3 and stats.total_words > 0
    embedder = HashEmbedder()
    store = NumpyVectorStore()
    await store.load(tmp_path / "index", index_meta(embedder, 40, 10, lock_path))
    hits = await retrieve("What is the Maturity Date?", embedder=embedder, store=store, k=2)
    assert hits[0].chunk.doc_id == "a16"


async def test_build_index_refuses_changed_file(tmp_path: Path) -> None:
    entries, raw_dir, lock_path = _corpus(tmp_path)
    (raw_dir / "a16.htm").write_bytes(b"<html>edited</html>")
    with pytest.raises(CorpusError, match="does not match"):
        await _build(tmp_path, entries, raw_dir, lock_path)


async def test_build_index_without_download(tmp_path: Path) -> None:
    entries, raw_dir, _ = _corpus(tmp_path)
    with pytest.raises(CorpusError, match="download_edgar"):
        await _build(tmp_path, entries, raw_dir, tmp_path / "no-lock.json")


def test_cli_lists_index_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    from credit_agreement_rag.cli import main

    with pytest.raises(SystemExit):
        main(["--help"])
    assert "index" in capsys.readouterr().out
