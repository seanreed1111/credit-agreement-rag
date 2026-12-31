"""The whole eval on three fixture questions with HashEmbedder, FakeAnswerer and FakeJudge."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from credit_agreement_rag.answering import FakeAnswerer
from credit_agreement_rag.embedding import HashEmbedder
from credit_agreement_rag.evalset import EvalQuestion
from credit_agreement_rag.evaluation import (
    EvalConfig,
    eastern_label,
    expected_docs_cited,
    quotes_found,
    run_eval,
    summary_markdown,
    write_results,
)
from credit_agreement_rag.judging import JUDGE_PROMPT, ClaudeJudge, FakeJudge, JudgeError
from credit_agreement_rag.models import Chunk, ScoredChunk, Verdict
from credit_agreement_rag.store import NumpyVectorStore

CHUNKS = {
    "a16:00001": (
        "\u201cMaturity Date\u201d shall mean with respect to all Loans, September 18, 2028."
    ),
    "base:00001": (
        "\u201cApplicable Margin\u201d shall mean 5.00% per annum for the original loans."
    ),
    "a15:00001": "an executed legal opinion of Latham & Watkins LLP, counsel to the Loan Parties",
}

QUESTIONS = [
    EvalQuestion(
        id="Q01",
        question="What is the Maturity Date?",
        answer="September 18, 2028.",
        difficulty="EASY",
        answer_type="static",
        citation_document="Sixteenth Amendment",
        citation_date="2026-06-01",
        citation_section="Section 1.2",
        verbatim_quote="with respect to all Loans, September 18, 2028",
        changed_across_amendments=False,
        expected_doc_ids=["a16"],
    ),
    EvalQuestion(
        id="Q02",
        question="What was the original Applicable Margin?",
        answer="5.00% per annum.",
        difficulty="HARD",
        answer_type="changed",
        citation_document="Term Loan Credit and Security Agreement (base)",
        citation_date="2021-08-05",
        citation_section="Section 1.2",
        verbatim_quote="\u201cApplicable Margin\u201d shall mean 5.00% per annum",
        changed_across_amendments=True,
        expected_doc_ids=["base"],
    ),
    EvalQuestion(
        id="Q03",
        question="What is the Fixed Charge Coverage Ratio?",
        answer="The documents don't contain it.",
        difficulty="HARD",
        answer_type="not_in_docs",
        citation_document="(none)",
        citation_date=None,
        citation_section=None,
        verbatim_quote="",
        changed_across_amendments=False,
        expected_doc_ids=[],
    ),
]

ANSWERS = {
    "What is the Maturity Date?": "The Maturity Date is September 18, 2028.",
    "What was the original Applicable Margin?": "6.00% per annum.",  # wrong on purpose
}


def _chunk(cid: str, text: str) -> Chunk:
    doc_id = cid.split(":")[0]
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=doc_id,
        doc_date=date(2026, 6, 1),
        section_label=None,
        header=f"[{doc_id} | 2026-06-01 | -]",
        text=text,
        search_text=text,
        first_block=0,
        last_block=0,
    )


async def _run(repeats: int = 1, questions: list[EvalQuestion] = QUESTIONS):
    embedder = HashEmbedder()
    store = NumpyVectorStore()
    chunks = [_chunk(cid, text) for cid, text in CHUNKS.items()]
    await store.add(chunks, await embedder.embed_documents([c.embed_text for c in chunks]))
    judge = FakeJudge()
    run = await run_eval(
        questions,
        embedder=embedder,
        store=store,
        answerer=FakeAnswerer(ANSWERS, model="claude-opus-5-5"),
        judge=judge,
        config=EvalConfig(
            top_k=2,
            max_concurrency=2,
            repeats=repeats,
            progress=False,
            settings={"answer_model": "claude-opus-5-5"},
        ),
        now=lambda: datetime(2026, 12, 19, 23, 31, 5, tzinfo=UTC),
        git_sha=lambda: "abc1234",
    )
    return run, judge


async def test_scores_per_question() -> None:
    run, judge = await _run()
    rows = {r.id: r for r in run.rows}
    assert rows["Q01"].scores == {
        "correctness": 1.0,
        "retrieval_hit": 1.0,
        "citation_doc_hit": 1.0,
        "citation_quote_hit": 1.0,
        "false_abstention": 0.0,
    }
    assert rows["Q01"].citations == ["a16:00001"]
    assert rows["Q02"].scores["correctness"] == 0.0
    assert rows["Q02"].scores["retrieval_hit"] == 1.0  # curly quotes in the gold quote still match
    assert rows["Q02"].scores["citation_doc_hit"] == 1.0
    assert rows["Q03"].scores == {"correctness": 1.0, "abstained_correctly": 1.0}
    assert rows["Q03"].not_in_documents is True
    assert sorted(judge.calls) == sorted(q.question for q in QUESTIONS)
    assert all(r.run == 1 and r.judge_reason == "fake judge" for r in run.rows)


def _hits(*chunks: tuple[str, str]) -> list[ScoredChunk]:
    return [ScoredChunk(chunk=_chunk(cid, text), score=1.0) for cid, text in chunks]


def _question(**changes: Any) -> EvalQuestion:
    return QUESTIONS[0].model_copy(update=changes)


def test_a_filing_counts_only_when_all_its_quotes_are_in_its_own_chunks() -> None:
    q = _question(evidence={"a10": ["12.00% per annum", "plus 2.00%"]}, expected_doc_ids=["a10"])
    margin, increase = ("a10:00001", "12.00% per annum"), ("a10:00007", "plus 2.00% as PIK")
    assert quotes_found(q, _hits(margin, increase))
    assert not quotes_found(q, _hits(margin))
    assert not quotes_found(q, _hits(margin, ("a15:00007", "plus 2.00% as PIK")))
    assert not quotes_found(q, [])


def test_one_filing_is_enough_unless_every_filing_is_needed() -> None:
    evidence = {"a07": ["shall not be tested"], "a08": ["Not Tested"]}
    either = _question(evidence=evidence, expected_doc_ids=["a07", "a08"])
    both = _question(evidence=evidence, expected_doc_ids=["a07", "a08"], sources_needed="all")
    a07, a08 = ("a07:00001", "shall not be tested until May 20"), ("a08:00002", "Not Tested")
    assert quotes_found(either, _hits(a08)) and expected_docs_cited(either, _hits(a08))
    assert not quotes_found(both, _hits(a08)) and not expected_docs_cited(both, _hits(a08))
    assert quotes_found(both, _hits(a07, a08)) and expected_docs_cited(both, _hits(a07, a08))
    assert not expected_docs_cited(either, _hits(("a01:00001", "Not Tested")))


async def test_absence_as_the_answer_is_graded_by_the_judge_alone() -> None:
    question = _question(
        id="Q90", answer="None.", answer_type="not_in_docs", absence_is_the_answer=True
    )
    run, _ = await _run(questions=[question])
    assert set(run.rows[0].scores) == {"correctness"}


async def test_repeats_rerun_every_case() -> None:
    run, _ = await _run(repeats=2)
    assert [(r.id, r.run) for r in run.rows] == [
        ("Q01", 1),
        ("Q01", 2),
        ("Q02", 1),
        ("Q02", 2),
        ("Q03", 1),
        ("Q03", 2),
    ]


async def test_summary_tables() -> None:
    run, _ = await _run()
    md = summary_markdown(run)
    assert "Run started 2026-12-19 6:31 PM EST at commit `abc1234`: 3 questions x 1 run(s)." in md
    assert "**Overall accuracy: 67%**" in md
    assert "| EASY | 1 | 100% | 100% | 100% | 100% |" in md
    assert "| HARD | 2 | 50% | 100% | 100% | 100% |" in md
    assert "| static | 1 | 100% | 100% | 100% | 100% |" in md
    assert "| changed | 1 | 0% | 100% | 100% | 100% |" in md
    assert "| not_in_docs | 1 | 100% | n/a | n/a | n/a |" in md
    assert "Correct abstentions on unanswerable questions: 100%" in md
    assert "False abstentions on answerable questions: 0%" in md
    assert "| Q02 | 1 | HARD | changed | 0 | 1 | base | fake judge |" in md


async def test_write_results(tmp_path: Path) -> None:
    run, _ = await _run()
    json_path, md_path = write_results(run, tmp_path)
    assert json_path.name == "20261219T233105Z-abc1234.json"
    assert md_path.name == "20261219T233105Z-abc1234.md"
    data = json.loads(json_path.read_text())
    assert len(data["rows"]) == 3
    assert data["totals"]["accuracy"] == pytest.approx(2 / 3)
    assert data["rows"][0]["retrieved_ids"][0] == "a16:00001"


def test_eastern_label() -> None:
    assert eastern_label(datetime(2026, 12, 19, 17, 0, tzinfo=UTC)) == "2026-12-19 12:00 PM EST"


# --- ClaudeJudge with a fake client --------------------------------------------------------


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    async def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def _judge_client(
    verdict: Verdict | None, stop_reason: str = "end_turn"
) -> tuple[Any, FakeMessages]:
    messages = FakeMessages(
        SimpleNamespace(
            model="claude-opus-5-5",
            stop_reason=stop_reason,
            usage=SimpleNamespace(input_tokens=600, output_tokens=500),
            parsed_output=verdict,
        )
    )
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


async def test_claude_judge_request_and_token_totals() -> None:
    client, messages = _judge_client(Verdict(grade="PARTIAL", reason="one of two dates"))
    judge = ClaudeJudge(client)
    verdict = await judge.grade("When?", "Nov 10 and Nov 13, 2023.", "November 10, 2023.")
    assert verdict.grade == "PARTIAL"
    kw = messages.kwargs
    assert kw["output_config"] == {"effort": "low"} and kw["output_format"] is Verdict
    assert kw["system"] == JUDGE_PROMPT
    content = kw["messages"][0]["content"]
    assert "Gold answer:\nNov 10 and Nov 13, 2023." in content
    assert "excerpt" not in content  # the judge never sees the chunks
    assert (judge.input_tokens, judge.output_tokens) == (600, 500)


async def test_claude_judge_refusal_raises() -> None:
    client, _ = _judge_client(None, stop_reason="refusal")
    with pytest.raises(JudgeError):
        await ClaudeJudge(client).grade("q", "a", "b")


def test_judge_rubric_covers_conflicts_and_abstention() -> None:
    assert "both" in JUDGE_PROMPT and "don't contain" in JUDGE_PROMPT
    assert "exactly" in JUDGE_PROMPT


# --- CLI guards (no index, no network) ------------------------------------------------------


def test_cli_eval_rejects_unknown_ids(capsys: pytest.CaptureFixture[str]) -> None:
    from credit_agreement_rag.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["eval", "--ids", "Q99"])
    assert exc.value.code == 1
    assert "Q99" in capsys.readouterr().err


def test_cli_ask_without_download_explains_next_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from credit_agreement_rag.cli import main

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["ask", "What is the Maturity Date?"])
    assert exc.value.code == 1
    assert "download_edgar" in capsys.readouterr().err
