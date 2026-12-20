"""ClaudeAnswerer with a fake Anthropic client (no network, no key) and the FakeAnswerer."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from credit_agreement_rag.answering import (
    FALLBACK_BETA,
    SYSTEM_PROMPT,
    ClaudeAnswerer,
    FakeAnswerer,
    build_user_message,
    format_excerpts,
    keep_valid_citations,
)
from credit_agreement_rag.cli import format_answer
from credit_agreement_rag.models import Answer, Chunk, ScoredChunk


def _hit(cid: str, text: str, score: float = 0.5) -> ScoredChunk:
    doc_id = cid.split(":")[0]
    chunk = Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        title="Sixteenth Amendment",
        doc_date=date(2026, 6, 1),
        section_label='Section 1.2, definition of "Maturity Date"',
        header='[Sixteenth Amendment | 2026-06-01 | Section 1.2, definition of "Maturity Date"]',
        text=text,
        search_text=text,
        first_block=0,
        last_block=0,
    )
    return ScoredChunk(chunk=chunk, score=score)


HITS = [
    _hit("a16:00412", "\u201cMaturity Date\u201d shall mean September 18, 2028.", 0.9),
    _hit("base:00007", "\u201cMaturity Date\u201d shall mean the fifth anniversary.", 0.8),
]


class FakeMessages:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] = {}

    async def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.response


def _client(messages: FakeMessages) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def _response(
    parsed: Answer | None,
    stop_reason: str = "end_turn",
    model: str = "claude-opus-5-5",
    category: str | None = None,
) -> Any:
    return SimpleNamespace(
        model=model,
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if stop_reason == "refusal" else None,
        usage=SimpleNamespace(input_tokens=4900, output_tokens=2000),
        parsed_output=parsed,
    )


def _ticks() -> Any:
    t = iter([10.0, 12.5])
    return lambda: next(t)


def test_excerpts_are_tagged_with_ids_and_headers_in_rank_order() -> None:
    text = format_excerpts(HITS)
    assert text.startswith('<excerpt id="a16:00412">\n[Sixteenth Amendment | 2026-06-01 |')
    assert text.index("a16:00412") < text.index("base:00007")
    assert text.count("</excerpt>") == 2
    assert build_user_message("When?", HITS).endswith("\n\nQuestion: When?")


def test_system_prompt_stays_naive_about_redlines() -> None:
    lowered = SYSTEM_PROMPT.lower()
    assert "not_in_documents" in SYSTEM_PROMPT and "citations" in SYSTEM_PROMPT
    for v2_topic in ("redline", "struck", "strikethrough", "most recent", "latest amendment"):
        assert v2_topic not in lowered


def test_keep_valid_citations_drops_unknown_and_duplicates() -> None:
    answer = Answer(
        answer="x", citations=["a16:00412", "zzz:1", "a16:00412"], not_in_documents=False
    )
    kept, invalid = keep_valid_citations(answer, ["a16:00412", "base:00007"])
    assert kept.citations == ["a16:00412"]
    assert invalid == 1


async def test_request_shape_and_ok_result() -> None:
    messages = FakeMessages(
        _response(
            Answer(
                answer="September 18, 2028.",
                citations=["a16:00412", "made:up"],
                not_in_documents=False,
            )
        )
    )
    answerer = ClaudeAnswerer(_client(messages), clock=_ticks())
    result = await answerer.answer("What is the current Maturity Date?", HITS)

    kw = messages.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["max_tokens"] == 16000
    assert kw["output_format"] is Answer
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["system"] == SYSTEM_PROMPT
    assert "thinking" not in kw  # Opus 5.5 runs adaptive thinking by default
    assert kw["messages"][0]["content"].endswith("Question: What is the current Maturity Date?")

    assert result.status == "ok"
    assert result.answer is not None and result.answer.citations == ["a16:00412"]
    assert result.invalid_citations == 1
    assert (result.input_tokens, result.output_tokens) == (4900, 2000)
    assert result.latency_s == pytest.approx(2.5)
    assert result.retrieved_ids == ["a16:00412", "base:00007"]
    assert result.model_served == "claude-opus-5-5"


async def test_records_fallback_model_that_served() -> None:
    messages = FakeMessages(
        _response(Answer(answer="x", citations=[], not_in_documents=True), model="claude-opus-4-8")
    )
    result = await ClaudeAnswerer(_client(messages)).answer("q", HITS)
    assert result.status == "ok" and result.model_served == "claude-opus-4-8"


async def test_refusal_is_recorded_not_retried() -> None:
    messages = FakeMessages(_response(None, stop_reason="refusal", category="cyber"))
    result = await ClaudeAnswerer(_client(messages)).answer("q", HITS)
    assert result.status == "refused"
    assert result.answer is None
    assert "cyber" in (result.error or "")


async def test_max_tokens_and_missing_output_are_errors() -> None:
    cut = await ClaudeAnswerer(
        _client(FakeMessages(_response(None, stop_reason="max_tokens")))
    ).answer("q", HITS)
    assert cut.status == "error" and cut.error == "hit max_tokens"
    empty = await ClaudeAnswerer(_client(FakeMessages(_response(None)))).answer("q", HITS)
    assert empty.status == "error" and empty.error == "no structured answer"


async def test_unparseable_output_is_an_error() -> None:
    class Strict(BaseModel):
        n: int

    try:
        Strict.model_validate_json('{"n": "x"')
    except ValidationError as exc:
        error = exc
    messages = FakeMessages(error=error)
    result = await ClaudeAnswerer(_client(messages)).answer("q", HITS)
    assert result.status == "error" and "unparseable" in (result.error or "")


async def test_fake_answerer() -> None:
    fake = FakeAnswerer({"When?": "September 18, 2028."})
    ok = await fake.answer("When?", HITS)
    assert ok.answer is not None and ok.answer.citations == ["a16:00412"]
    unknown = await fake.answer("Anything else?", HITS)
    assert unknown.answer is not None and unknown.answer.not_in_documents
    assert [q for q, _ in fake.calls] == ["When?", "Anything else?"]


async def test_format_answer_lists_citations_and_top_chunks() -> None:
    result = await FakeAnswerer({"When?": "September 18, 2028."}).answer("When?", HITS)
    text = format_answer(result, HITS)
    assert text.startswith("September 18, 2028.")
    assert (
        'a16:00412  Sixteenth Amendment, 2026-06-01, Section 1.2, definition of "Maturity Date"'
        in text
    )
    assert "Top chunks: a16:00412 (0.900), base:00007 (0.800)" in text
