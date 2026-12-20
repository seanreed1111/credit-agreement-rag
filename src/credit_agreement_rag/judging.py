"""LLM judge: grades a system answer against the gold answer. It never sees the chunks."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from credit_agreement_rag.answering import FALLBACK_BETA
from credit_agreement_rag.models import Verdict
from credit_agreement_rag.textnorm import match_key

JUDGE_PROMPT = """\
You grade answers to questions about a term loan credit agreement and its amendments.
You get the question, the gold answer and the system's answer. Grade the system's answer:

- CORRECT: it says what the gold answer says. Equivalent wording is fine, and extra correct
  detail is fine. Numbers, percentages, amounts and dates must match the gold answer exactly.
- PARTIAL: it gets part of the gold answer right and contradicts none of it, for example one
  of two required values.
- WRONG: it contradicts the gold answer, gives a different number or date, or misses the point.

Special cases:
- When the gold answer says the documents don't contain the answer, CORRECT means the system
  says the documents don't contain it. Any substantive answer is WRONG.
- When the gold answer says the sources conflict and gives two values, CORRECT requires both
  values; one of them alone is PARTIAL.

Give the grade and a one-line reason."""


class JudgeError(RuntimeError):
    pass


def judge_message(question: str, gold_answer: str, system_answer: str) -> str:
    return (
        f"Question:\n{question}\n\nGold answer:\n{gold_answer}\n\nSystem answer:\n{system_answer}"
    )


class ClaudeJudge:
    """Judge backed by Claude Opus 5.5 at low effort, with a structured Verdict."""

    def __init__(
        self,
        client: Any,  # anthropic.AsyncAnthropic; typed loosely so tests can pass a fake
        *,
        model: str = "claude-opus-5-5",
        effort: str = "low",
        max_tokens: int = 4000,
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self.input_tokens = 0
        self.output_tokens = 0

    async def grade(self, question: str, gold_answer: str, system_answer: str) -> Verdict:
        try:
            response = await self._client.beta.messages.parse(
                model=self._model,
                max_tokens=self._max_tokens,
                system=JUDGE_PROMPT,
                messages=[
                    {"role": "user", "content": judge_message(question, gold_answer, system_answer)}
                ],
                output_config={"effort": self._effort},
                output_format=Verdict,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except ValidationError as exc:
            raise JudgeError(f"unparseable verdict: {exc}") from exc
        self.input_tokens += response.usage.input_tokens or 0
        self.output_tokens += response.usage.output_tokens or 0
        if response.stop_reason in ("refusal", "max_tokens"):
            raise JudgeError(f"judge stopped: {response.stop_reason}")
        verdict = response.parsed_output
        if verdict is None:
            raise JudgeError("no structured verdict")
        return verdict


class FakeJudge:
    """Judge for tests: CORRECT when the gold answer's text appears in the system answer."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls: list[str] = []

    async def grade(self, question: str, gold_answer: str, system_answer: str) -> Verdict:
        self.calls.append(question)
        gold = match_key(gold_answer).rstrip(".")
        if "don't contain" in gold or "not in the documents" in gold:
            ok = "don't contain" in match_key(system_answer)
        else:
            ok = gold in match_key(system_answer)
        return Verdict(grade="CORRECT" if ok else "WRONG", reason="fake judge")
