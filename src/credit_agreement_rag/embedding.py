"""Embedders: fastembed with nomic-embed-text-v1.5 for real runs, a hashing fake for tests."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

# nomic-embed-text-v1.5 is trained with task prefixes; leaving them off silently lowers recall.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
KNOWN_DIMS = {"nomic-ai/nomic-embed-text-v1.5": 768}


class _TextEmbeddingModel(Protocol):
    def embed(self, documents: Sequence[str], batch_size: int = ...) -> Iterable[np.ndarray]: ...


def _load_fastembed(model_name: str, cache_dir: Path | None) -> _TextEmbeddingModel:
    from fastembed import TextEmbedding  # imported lazily: tests never load the model

    return TextEmbedding(model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class FastEmbedEmbedder:
    """Local ONNX embeddings on CPU. No API key and no cost; first use downloads the model."""

    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5",
        *,
        batch_size: int = 32,
        cache_dir: Path | None = None,
        model_factory: Callable[[str, Path | None], _TextEmbeddingModel] = _load_fastembed,
    ) -> None:
        if model_name not in KNOWN_DIMS:
            raise ValueError(f"unknown embedding model {model_name!r}; add its dimension")
        self.model_name = model_name
        self.dim = KNOWN_DIMS[model_name]
        self._batch_size = batch_size
        self._cache_dir = cache_dir
        self._factory = model_factory
        self._model: _TextEmbeddingModel | None = None

    def _embed_sync(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            self._model = self._factory(self.model_name, self._cache_dir)
        vectors = np.array(list(self._model.embed(texts, batch_size=self._batch_size)))
        if vectors.shape != (len(texts), self.dim):
            raise ValueError(f"expected {(len(texts), self.dim)} vectors, got {vectors.shape}")
        return l2_normalize(vectors)

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        # fastembed is synchronous, so run it in a worker thread
        return await asyncio.to_thread(self._embed_sync, [DOC_PREFIX + t for t in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        vectors = await asyncio.to_thread(self._embed_sync, [QUERY_PREFIX + text])
        return vectors[0]


_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder for tests: shared words, similar vectors."""

    def __init__(self, dim: int = 256, model_name: str = "hash-bow") -> None:
        self.dim = dim
        self.model_name = model_name

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.sha256(token.encode()).digest()
            vec[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return vec

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(t) for t in texts]))

    async def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vector(text))
