"""One Claude call per question over the retrieved excerpts, with validated chunk citations.

v1's prompt is deliberately plain: answer from the excerpts, cite them, say when the answer
isn't there. It says nothing about redlines, amendment order or dates; that is v2's job.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import structlog
from pydantic import ValidationError

from credit_agreement_rag.models import Answer, AnswerResult, ScoredChunk

log = structlog.get_logger()

FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_MAX_TOKENS = 16000

SYSTEM_PROMPT = """\
You answer questions about a term loan credit agreement and the documents that amend it.

Answer only from the numbered excerpts in the user's message. Each excerpt starts with a
header line naming its document, date and section.

- Put the chunk id of every excerpt you relied on in citations, exactly as it appears in the
  excerpt's id attribute.
- If the excerpts don't contain the answer, set not_in_documents to true and say in the
  answer that the documents provided don't contain it. Don't answer from outside knowledge.
- Quote figures, percentages, dates and defined terms exactly as written in the excerpts.
- Keep the answer short: the answer first, then at most a sentence or two of support."""


def format_excerpts(chunks: Sequence[ScoredChunk]) -> str:
    """Excerpts in rank order: <excerpt id="a16:00412">, the header line, then the text."""
    return "\n\n".join(
        f'<excerpt id="{s.chunk.chunk_id}">\n{s.chunk.header}\n{s.chunk.text}\n</excerpt>'
        for s in chunks
    )


def build_user_message(question: str, chunks: Sequence[ScoredChunk]) -> str:
    return f"{format_excerpts(chunks)}\n\nQuestion: {question}"


def keep_valid_citations(answer: Answer, retrieved_ids: Sequence[str]) -> tuple[Answer, int]:
    """Drop citations that are not among the retrieved chunk ids; return how many were dropped.
    Order is kept and duplicates are removed."""
    allowed = set(retrieved_ids)
    kept: list[str] = []
    invalid = 0
    for cid in answer.citations:
        if cid not in allowed:
            invalid += 1
        elif cid not in kept:
            kept.append(cid)
    return answer.model_copy(update={"citations": kept}), invalid


class ClaudeAnswerer:
    """Answerer backed by the Anthropic Messages API (anthropic SDK 2.23.0, AsyncAnthropic).

    Uses the beta parse helper for a validated Answer, and opts into Anthropic's server-side
    refusal fallback, which reruns a declined request on a fallback model in the same call.
    """

    def __init__(
        self,
        client: Any,  # anthropic.AsyncAnthropic; typed loosely so tests can pass a fake
        *,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._clock = clock

    async def answer(self, question: str, chunks: Sequence[ScoredChunk]) -> AnswerResult:
        retrieved_ids = [s.chunk.chunk_id for s in chunks]
        started = self._clock()
        try:
            response = await self._client.beta.messages.parse(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_user_message(question, chunks)}],
                output_config={"effort": self._effort},
                output_format=Answer,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except ValidationError as exc:
            # The SDK parses text blocks while building the response, so output cut off
            # mid-answer (or a decline after partial output) surfaces here, not as a status.
            return AnswerResult(
                answer=None,
                status="error",
                latency_s=self._clock() - started,
                retrieved_ids=retrieved_ids,
                error=f"unparseable answer: {exc.errors()[0]['msg'] if exc.errors() else exc}",
            )
        latency = self._clock() - started
        usage = response.usage
        base = AnswerResult(
            answer=None,
            status="error",
            model_served=response.model,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            latency_s=latency,
            retrieved_ids=retrieved_ids,
        )
        # Check stop_reason before reading content.
        if response.stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            log.warning("refused", model=response.model, category=category)
            return base.model_copy(update={"status": "refused", "error": f"refusal: {category}"})
        if response.stop_reason == "max_tokens":
            return base.model_copy(update={"error": "hit max_tokens"})
        parsed = response.parsed_output
        if parsed is None:
            return base.model_copy(update={"error": "no structured answer"})
        answer, invalid = keep_valid_citations(parsed, retrieved_ids)
        if response.model != self._model:
            log.info("served_by_fallback", requested=self._model, served=response.model)
        return base.model_copy(
            update={"answer": answer, "status": "ok", "invalid_citations": invalid}
        )


class FakeAnswerer:
    """Answerer for tests: canned answers by question, citing the top retrieved chunk."""

    def __init__(self, answers: dict[str, str] | None = None, model: str = "fake") -> None:
        self._answers = answers or {}
        self._model = model
        self.calls: list[tuple[str, list[str]]] = []

    async def answer(self, question: str, chunks: Sequence[ScoredChunk]) -> AnswerResult:
        ids = [s.chunk.chunk_id for s in chunks]
        self.calls.append((question, ids))
        text = self._answers.get(question)
        if text is None:
            answer = Answer(
                answer="The documents provided don't contain this.",
                citations=[],
                not_in_documents=True,
            )
        else:
            answer = Answer(answer=text, citations=ids[:1], not_in_documents=False)
        return AnswerResult(answer=answer, status="ok", model_served=self._model, retrieved_ids=ids)
