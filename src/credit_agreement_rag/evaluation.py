"""The eval runner: every question through embed, retrieve and answer, then scored.

The headline is answer accuracy graded by the judge against the gold answers. Retrieval and
citation scores sit beside it, so a failure can be traced to retrieval or to the answer.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from credit_agreement_rag.evalset import EvalQuestion
from credit_agreement_rag.models import AnswerResult, ScoredChunk
from credit_agreement_rag.pipeline import retrieve
from credit_agreement_rag.protocols import Answerer, Embedder, Judge, VectorStore
from credit_agreement_rag.textnorm import contains

GRADE_VALUES = {"CORRECT": 1.0, "PARTIAL": 0.5, "WRONG": 0.0}
SCORE_NAMES = (
    "correctness",
    "retrieval_hit",
    "citation_doc_hit",
    "citation_quote_hit",
    "abstained_correctly",
    "false_abstention",
)
EASTERN = ZoneInfo("America/New_York")


class TaskOutput(BaseModel):
    result: AnswerResult
    hits: list[ScoredChunk]

    def cited_chunks(self) -> list[ScoredChunk]:
        cited = set(self.result.answer.citations) if self.result.answer else set()
        return [h for h in self.hits if h.chunk.chunk_id in cited]


def system_answer_text(result: AnswerResult) -> str:
    if result.answer is None:
        return f"(no answer: {result.status})"
    text = result.answer.answer
    if result.answer.not_in_documents:
        text += "\n(The system says the documents don't contain this.)"
    return text


# --- exact-match checks ------------------------------------------------------------------


def quotes_found(q: EvalQuestion, chunks: Sequence[ScoredChunk]) -> bool:
    """True when the chunks hold the quotes that prove the gold answer.

    A filing counts when every quote needed from it is in its own chunks. Then one filing is
    enough, or all of them are needed, as the question says. A question without evidence has
    one quote, which may come from any filing.
    """
    if not q.evidence:
        return any(contains(h.chunk.text, q.verbatim_quote) for h in chunks)

    def proves(doc_id: str, quotes: list[str]) -> bool:
        texts = [h.chunk.text for h in chunks if h.chunk.doc_id == doc_id]
        return all(any(contains(text, quote) for text in texts) for quote in quotes)

    enough = all if q.sources_needed == "all" else any
    return enough(proves(doc_id, quotes) for doc_id, quotes in q.evidence.items())


def expected_docs_cited(q: EvalQuestion, cited: Sequence[ScoredChunk]) -> bool:
    """True when a cited chunk is from an expected filing, or one from each if all are needed."""
    enough = all if q.sources_needed == "all" else any
    cited_ids = {h.chunk.doc_id for h in cited}
    return enough(doc_id in cited_ids for doc_id in q.expected_doc_ids)


# --- evaluators ------------------------------------------------------------------------


@dataclass
class Correctness(Evaluator[EvalQuestion, TaskOutput, None]):
    """Judge grade: CORRECT 1, PARTIAL 0.5, WRONG 0. A missing answer scores 0."""

    judge: Judge

    async def evaluate(self, ctx: EvaluatorContext[EvalQuestion, TaskOutput, None]) -> Any:
        q, out = ctx.inputs, ctx.output
        if out.result.answer is None:
            return {"correctness": EvaluationReason(0.0, f"no answer ({out.result.status})")}
        verdict = await self.judge.grade(q.question, q.answer, system_answer_text(out.result))
        return {"correctness": EvaluationReason(GRADE_VALUES[verdict.grade], verdict.reason)}


@dataclass
class RetrievalAndCitations(Evaluator[EvalQuestion, TaskOutput, None]):
    """Deterministic scores. Each one is only recorded for the questions it applies to."""

    def evaluate(self, ctx: EvaluatorContext[EvalQuestion, TaskOutput, None]) -> Any:
        q, out = ctx.inputs, ctx.output
        answer = out.result.answer
        abstained = bool(answer and answer.not_in_documents)
        if q.absence_is_the_answer:
            return {}  # either value of not_in_documents is right; the judge grades the answer
        if not q.answerable:
            return {"abstained_correctly": float(abstained)}
        cited = out.cited_chunks()
        return {
            "retrieval_hit": float(quotes_found(q, out.hits)),
            "citation_doc_hit": float(expected_docs_cited(q, cited)),
            "citation_quote_hit": float(quotes_found(q, cited)),
            "false_abstention": float(abstained),
        }


# --- running ----------------------------------------------------------------------------


class ResultRow(BaseModel):
    id: str
    run: int
    question: str
    difficulty: str
    answer_type: str
    gold_answer: str
    answer: str | None
    not_in_documents: bool | None
    citations: list[str]
    status: str
    model_served: str | None
    retrieved_ids: list[str]
    scores: dict[str, float]
    judge_reason: str | None
    input_tokens: int
    output_tokens: int
    latency_s: float
    invalid_citations: int
    error: str | None
    evaluator_failures: list[str] = []


class EvalRun(BaseModel):
    started_at_utc: datetime
    git_sha: str
    settings: dict[str, Any]
    rows: list[ResultRow]
    judge_input_tokens: int
    judge_output_tokens: int
    price_input_per_mtok: float
    price_output_per_mtok: float

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.rows) + self.judge_input_tokens

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.rows) + self.judge_output_tokens

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens * self.price_input_per_mtok
            + self.output_tokens * self.price_output_per_mtok
        ) / 1_000_000


@dataclass
class EvalConfig:
    top_k: int = 8
    max_concurrency: int = 4
    repeats: int = 1
    progress: bool = True
    price_input_per_mtok: float = 4.0
    price_output_per_mtok: float = 20.0
    settings: dict[str, Any] = field(default_factory=dict)


def git_short_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "nogit"
    return out.stdout.strip() or "nogit"


async def run_eval(
    questions: Sequence[EvalQuestion],
    *,
    embedder: Embedder,
    store: VectorStore,
    answerer: Answerer,
    judge: Judge,
    config: EvalConfig,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    git_sha: Callable[[], str] = git_short_sha,
) -> EvalRun:
    started = now()

    async def task(q: EvalQuestion) -> TaskOutput:
        hits = await retrieve(q.question, embedder=embedder, store=store, k=config.top_k)
        result = await answerer.answer(q.question, hits)
        return TaskOutput(result=result, hits=hits)

    dataset = Dataset[EvalQuestion, TaskOutput, None](
        name="quantum-term-loan",
        cases=[Case(name=q.id, inputs=q) for q in questions],
        evaluators=[Correctness(judge), RetrievalAndCitations()],
    )
    report = await dataset.evaluate(
        task,
        max_concurrency=config.max_concurrency,
        repeat=config.repeats,
        progress=config.progress,
    )
    if report.failures:
        names = ", ".join(f.name for f in report.failures)
        raise RuntimeError(f"the task failed for: {names}")

    rows: list[ResultRow] = []
    run_counter: dict[str, int] = {}
    for case in sorted(report.cases, key=lambda c: c.name):
        q: EvalQuestion = case.inputs
        run_counter[q.id] = run_counter.get(q.id, 0) + 1
        out: TaskOutput = case.output
        res = out.result
        scores = {name: float(s.value) for name, s in case.scores.items()}
        reason = case.scores["correctness"].reason if "correctness" in case.scores else None
        rows.append(
            ResultRow(
                id=q.id,
                run=run_counter[q.id],
                question=q.question,
                difficulty=q.difficulty,
                answer_type=q.answer_type,
                gold_answer=q.answer,
                answer=res.answer.answer if res.answer else None,
                not_in_documents=res.answer.not_in_documents if res.answer else None,
                citations=res.answer.citations if res.answer else [],
                status=res.status,
                model_served=res.model_served,
                retrieved_ids=res.retrieved_ids,
                scores=scores,
                judge_reason=reason,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                latency_s=res.latency_s,
                invalid_citations=res.invalid_citations,
                error=res.error,
                evaluator_failures=[
                    f"{f.name}: {f.error_message}" for f in case.evaluator_failures
                ],
            )
        )
    rows.sort(key=lambda r: (r.id, r.run))
    return EvalRun(
        started_at_utc=started,
        git_sha=git_sha(),
        settings=config.settings,
        rows=rows,
        judge_input_tokens=getattr(judge, "input_tokens", 0),
        judge_output_tokens=getattr(judge, "output_tokens", 0),
        price_input_per_mtok=config.price_input_per_mtok,
        price_output_per_mtok=config.price_output_per_mtok,
    )


# --- reporting ----------------------------------------------------------------------------


def _mean(rows: Sequence[ResultRow], score: str) -> float | None:
    values = [r.scores[score] for r in rows if score in r.scores]
    return sum(values) / len(values) if values else None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _group_table(run: EvalRun, key: str, order: Sequence[str]) -> list[str]:
    lines = [
        f"| {key.replace('_', ' ')} | questions | accuracy | retrieval hit | citation doc hit "
        "| citation quote hit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for value in order:
        group = [r for r in run.rows if getattr(r, key) == value]
        if not group:
            continue
        n = len({r.id for r in group})
        lines.append(
            f"| {value} | {n} | {_pct(_mean(group, 'correctness'))} "
            f"| {_pct(_mean(group, 'retrieval_hit'))} | {_pct(_mean(group, 'citation_doc_hit'))} "
            f"| {_pct(_mean(group, 'citation_quote_hit'))} |"
        )
    return lines


def eastern_label(ts: datetime) -> str:
    """US Eastern time, labeled EST, e.g. "2026-12-19 6:31 PM EST"."""
    local = ts.astimezone(EASTERN)
    return local.strftime("%Y-%m-%d ") + local.strftime("%I:%M %p").lstrip("0") + " EST"


def summary_markdown(run: EvalRun) -> str:
    rows = run.rows
    n_questions = len({r.id for r in rows})
    repeats = max((r.run for r in rows), default=1)
    refused = sum(r.status == "refused" for r in rows)
    errors = sum(r.status == "error" for r in rows)
    fallback = sum(
        1 for r in rows if r.model_served and r.model_served != run.settings.get("answer_model")
    )
    judge_failures = sum(1 for r in rows if r.evaluator_failures)
    lines = [
        "# Eval results: credit-agreement-rag",
        "",
        f"Run started {eastern_label(run.started_at_utc)} at commit `{run.git_sha}`: "
        f"{n_questions} questions x {repeats} run(s).",
        "",
        f"**Overall accuracy: {_pct(_mean(rows, 'correctness'))}** "
        "(judge grade: CORRECT 1, PARTIAL 0.5, WRONG 0).",
        "",
        "## By difficulty",
        "",
        *_group_table(run, "difficulty", ("EASY", "MEDIUM", "HARD")),
        "",
        "## By answer type",
        "",
        *_group_table(run, "answer_type", ("static", "changed", "not_in_docs")),
        "",
        "## Abstention and errors",
        "",
        "- Correct abstentions on unanswerable questions: "
        f"{_pct(_mean(rows, 'abstained_correctly'))}",
        f"- False abstentions on answerable questions: {_pct(_mean(rows, 'false_abstention'))}",
        f"- Refused: {refused}. Errors: {errors}. Answers served by a fallback model: {fallback}.",
        f"- Citations dropped as not among the excerpts: {sum(r.invalid_citations for r in rows)}",
        f"- Judge failures (not graded): {judge_failures}",
        "",
        "## Tokens and cost",
        "",
        f"- Input tokens: {run.input_tokens:,}. Output tokens (thinking included): "
        f"{run.output_tokens:,}.",
        f"- Estimated cost: ${run.cost_usd:.2f} at ${run.price_input_per_mtok:g} in and "
        f"${run.price_output_per_mtok:g} out per million tokens.",
        "",
        "Retrieval and citation hits are exact-substring checks on the gold quotes, so they are "
        "a lower bound. A question that needs several quotes or filings is a hit only when all "
        "of them are there. Q19's and Q26's quotes are short and can match unrelated chunks.",
        "",
        "## Per question",
        "",
        "| id | run | difficulty | type | grade | retrieval | cited docs | judge reason |",
        "|---|---:|---|---|---:|---:|---|---|",
    ]
    for r in rows:
        cited_docs = sorted({c.split(":")[0] for c in r.citations})
        retrieval = r.scores.get("retrieval_hit")
        reason = (r.judge_reason or r.error or "").replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {r.id} | {r.run} | {r.difficulty} | {r.answer_type} "
            f"| {r.scores.get('correctness', 0):g} "
            f"| {'-' if retrieval is None else f'{retrieval:g}'} "
            f"| {', '.join(cited_docs) or '-'} | {reason} |"
        )
    return "\n".join(lines) + "\n"


def write_results(run: EvalRun, results_dir: Path) -> tuple[Path, Path]:
    """Write <UTC timestamp>-<short sha>.json and .md; return both paths."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{run.started_at_utc.astimezone(UTC):%Y%m%dT%H%M%SZ}-{run.git_sha}"
    json_path = results_dir / f"{stem}.json"
    md_path = results_dir / f"{stem}.md"
    payload = run.model_dump(mode="json")
    payload["totals"] = {
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "cost_usd": round(run.cost_usd, 4),
        "accuracy": _mean(run.rows, "correctness"),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(summary_markdown(run), encoding="utf-8")
    return json_path, md_path
