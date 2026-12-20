"""Data shapes shared by every stage: corpus, parsing, chunking, retrieval, answers and grading."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EDGAR_ARCHIVE_BASE = "https://www.sec.gov/Archives/edgar/data"
QUANTUM_CIK = "709283"


class ManifestEntry(BaseModel):
    """One filing in corpus/documents.toml."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    doc_date: date
    accession: str
    filename: str
    has_conformed_copy: bool = False
    expect_text: str = Field(description="Phrase that must appear in the file's text.")

    @property
    def url(self) -> str:
        """EDGAR archive URL: <base>/<cik>/<accession without dashes>/<filename>."""
        folder = self.accession.replace("-", "")
        return f"{EDGAR_ARCHIVE_BASE}/{QUANTUM_CIK}/{folder}/{self.filename}"


class Block(BaseModel):
    """One unit of text from a parsed filing: a paragraph, list item, heading or table row."""

    text: str
    search_text: str = Field(description="Normalized text, used only for exact-match scoring.")
    section_label: str | None = None
    order: int


class ParsedDocument(BaseModel):
    doc_id: str
    title: str
    doc_date: date
    blocks: list[Block]


class Chunk(BaseModel):
    """A fixed-size window of a parsed document, with a header used when embedding."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    title: str
    doc_date: date
    section_label: str | None
    header: str
    text: str
    search_text: str
    first_block: int
    last_block: int

    @property
    def embed_text(self) -> str:
        """What the embedder sees: the header line, then the chunk text."""
        return f"{self.header}\n{self.text}"


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


class IndexMeta(BaseModel):
    """Settings an index was built with. A saved index only loads when these match."""

    model_config = ConfigDict(frozen=True)

    embedding_model: str
    dim: int
    chunk_words: int
    chunk_overlap_words: int
    manifest_lock_sha256: str


class FetchResponse(BaseModel):
    status: int
    headers: dict[str, str]
    body: bytes


class Answer(BaseModel):
    """The structured reply the answer model must return."""

    answer: str = Field(description="Plain-language answer, or why it can't be answered.")
    citations: list[str] = Field(
        description='Chunk ids of the excerpts the answer relies on, e.g. "a16:00412".'
    )
    not_in_documents: bool = Field(description="True when the excerpts don't contain the answer.")


AnswerStatus = Literal["ok", "refused", "error"]


class AnswerResult(BaseModel):
    answer: Answer | None
    status: AnswerStatus
    model_served: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    retrieved_ids: list[str] = Field(default_factory=list)
    invalid_citations: int = 0
    error: str | None = None


Grade = Literal["CORRECT", "PARTIAL", "WRONG"]


class Verdict(BaseModel):
    grade: Grade
    reason: str = Field(description="One line explaining the grade.")
