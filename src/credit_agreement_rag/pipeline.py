"""Index building and retrieval, shared by `cra index`, `cra ask` and `cra eval`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from credit_agreement_rag.corpus import DEFAULT_LOCK, load_lock, sha256_file
from credit_agreement_rag.models import Chunk, IndexMeta, ManifestEntry, ScoredChunk
from credit_agreement_rag.protocols import Chunker, Embedder, Parser, VectorStore


class CorpusError(RuntimeError):
    pass


@dataclass
class DocStats:
    doc_id: str
    words: int
    chunks: int


@dataclass
class IndexStats:
    docs: list[DocStats] = field(default_factory=list)

    @property
    def total_chunks(self) -> int:
        return sum(d.chunks for d in self.docs)

    @property
    def total_words(self) -> int:
        return sum(d.words for d in self.docs)


def index_meta(
    embedder: Embedder, chunk_words: int, chunk_overlap_words: int, lock_path: Path = DEFAULT_LOCK
) -> IndexMeta:
    """The meta an index must have to be used with the current settings and corpus."""
    if not lock_path.exists():
        raise CorpusError(
            f"{lock_path} not found; run scripts/download_edgar.py to download the filings"
        )
    return IndexMeta(
        embedding_model=embedder.model_name,
        dim=embedder.dim,
        chunk_words=chunk_words,
        chunk_overlap_words=chunk_overlap_words,
        manifest_lock_sha256=sha256_file(lock_path),
    )


def read_raw(entries: Sequence[ManifestEntry], raw_dir: Path, lock_path: Path) -> dict[str, bytes]:
    """Read every downloaded filing and check it against the lock."""
    lock = load_lock(lock_path)
    out: dict[str, bytes] = {}
    for entry in entries:
        path = raw_dir / f"{entry.id}.htm"
        locked = lock.documents.get(entry.id)
        if locked is None or not path.exists():
            raise CorpusError(
                f"{entry.id}: {path} is missing or not in {lock_path}; "
                "run scripts/download_edgar.py"
            )
        data = path.read_bytes()
        if sha256_file(path) != locked.sha256:
            raise CorpusError(f"{entry.id}: {path} does not match the sha256 in {lock_path}")
        out[entry.id] = data
    return out


async def build_index(
    entries: Sequence[ManifestEntry],
    *,
    parser: Parser,
    chunker: Chunker,
    embedder: Embedder,
    store: VectorStore,
    raw_dir: Path,
    index_dir: Path,
    lock_path: Path,
    chunk_words: int,
    chunk_overlap_words: int,
) -> IndexStats:
    meta = index_meta(embedder, chunk_words, chunk_overlap_words, lock_path)
    raw = read_raw(entries, raw_dir, lock_path)
    stats = IndexStats()
    all_chunks: list[Chunk] = []
    for entry in entries:
        doc = parser.parse(entry, raw[entry.id])
        chunks = chunker.chunk(doc)
        words = sum(len(b.text.split()) for b in doc.blocks)
        stats.docs.append(DocStats(doc_id=entry.id, words=words, chunks=len(chunks)))
        all_chunks.extend(chunks)
    vectors = await embedder.embed_documents([c.embed_text for c in all_chunks])
    await store.add(all_chunks, vectors)
    await store.save(index_dir, meta)
    return stats


async def retrieve(
    question: str, *, embedder: Embedder, store: VectorStore, k: int
) -> list[ScoredChunk]:
    query = await embedder.embed_query(question)
    return await store.search(query, k)
