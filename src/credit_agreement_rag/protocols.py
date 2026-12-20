"""Swappable components. Each stage depends on these protocols, never on a concrete class."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from credit_agreement_rag.models import (
    AnswerResult,
    Chunk,
    FetchResponse,
    IndexMeta,
    ManifestEntry,
    ParsedDocument,
    ScoredChunk,
    Verdict,
)


class Parser(Protocol):  # sync: pure CPU, no I/O
    def parse(self, entry: ManifestEntry, html: bytes) -> ParsedDocument: ...


class Chunker(Protocol):  # sync
    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...


class Embedder(Protocol):
    model_name: str
    dim: int

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    async def embed_query(self, text: str) -> np.ndarray: ...


class VectorStore(Protocol):
    async def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...
    async def search(self, query_vector: np.ndarray, k: int) -> list[ScoredChunk]: ...
    async def save(self, path: Path, meta: IndexMeta) -> None: ...
    async def load(self, path: Path, expected: IndexMeta) -> None: ...  # raises if meta differs


class Answerer(Protocol):
    async def answer(self, question: str, chunks: Sequence[ScoredChunk]) -> AnswerResult: ...


class Judge(Protocol):
    async def grade(self, question: str, gold_answer: str, system_answer: str) -> Verdict: ...


class Fetcher(Protocol):  # used by scripts/download_edgar.py
    async def get(self, url: str, headers: Mapping[str, str]) -> FetchResponse: ...
