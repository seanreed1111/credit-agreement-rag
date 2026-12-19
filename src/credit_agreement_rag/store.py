"""Brute-force in-memory vector store, persisted to data/index/."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from credit_agreement_rag.embedding import l2_normalize
from credit_agreement_rag.models import Chunk, IndexMeta, ScoredChunk

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.jsonl"
META_FILE = "index_meta.json"


class IndexNotFoundError(FileNotFoundError):
    pass


class IndexMismatchError(ValueError):
    pass


class NumpyVectorStore:
    """L2-normalized float32 rows; search is one dot product and argpartition."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunks)

    async def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return
        vectors = l2_normalize(vectors)
        self._vectors = vectors if not self._chunks else np.vstack([self._vectors, vectors])
        self._chunks.extend(chunks)

    async def search(self, query_vector: np.ndarray, k: int) -> list[ScoredChunk]:
        if not self._chunks or k <= 0:
            return []
        scores = self._vectors @ l2_normalize(query_vector)
        k = min(k, len(self._chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = sorted(top.tolist(), key=lambda i: (-float(scores[i]), i))
        return [ScoredChunk(chunk=self._chunks[i], score=float(scores[i])) for i in top]

    async def save(self, path: Path, meta: IndexMeta) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / VECTORS_FILE, self._vectors)
        lines = [c.model_dump_json() for c in self._chunks]
        (path / CHUNKS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
        (path / META_FILE).write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")

    async def load(self, path: Path, expected: IndexMeta) -> None:
        meta_path = path / META_FILE
        if not meta_path.exists():
            raise IndexNotFoundError(f"no index at {path}; run `cra index` first")
        found = IndexMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if found != expected:
            diffs = [
                f"{name}: index has {getattr(found, name)!r}, settings want "
                f"{getattr(expected, name)!r}"
                for name in IndexMeta.model_fields
                if getattr(found, name) != getattr(expected, name)
            ]
            raise IndexMismatchError(
                "the saved index was built with other settings; re-run `cra index`.\n  "
                + "\n  ".join(diffs)
            )
        self._vectors = np.load(path / VECTORS_FILE)
        self._chunks = [
            Chunk.model_validate(json.loads(line))
            for line in (path / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(self._chunks) != len(self._vectors):
            raise IndexMismatchError("chunks.jsonl and vectors.npy have different lengths")
