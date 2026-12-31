"""The eval set: conversion from the rag-source-datasets cases, and loading the JSONL."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from credit_agreement_rag.corpus import DEFAULT_MANIFEST, load_manifest
from credit_agreement_rag.models import ManifestEntry

DEFAULT_QUESTIONS = Path("evals/questions.jsonl")
DEFAULT_CASES = Path("evals/source/quantum_term_loan_eval_cases.jsonl")

Difficulty = Literal["EASY", "MEDIUM", "HARD"]
AnswerType = Literal["static", "changed", "not_in_docs"]

# The first quote gives the whole answer to these, and the others only back it up.
_FIRST_QUOTE_IS_ENOUGH = frozenset({"Q51", "Q56"})


class EvalQuestion(BaseModel):
    id: str
    question: str
    answer: str
    difficulty: Difficulty
    answer_type: AnswerType
    citation_document: str
    citation_date: str | None
    citation_section: str | None
    verbatim_quote: str
    changed_across_amendments: bool
    expected_doc_ids: list[str]

    # The first 36 questions leave these at their defaults and are scored on verbatim_quote.
    evidence: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Manifest id of each filing that can prove the answer, with every quote "
        "needed from it.",
    )
    sources_needed: Literal["any", "all"] = Field(
        "any", description="Whether one filing in evidence is enough, or each one is needed."
    )
    absence_is_the_answer: bool = Field(
        False,
        description="The filings show that the thing doesn't exist, so an answer of 'none' is "
        "right whether or not the system also sets not_in_documents.",
    )

    @property
    def answerable(self) -> bool:
        return self.answer_type != "not_in_docs"


def _doc_ids_by_date(manifest: Iterable[ManifestEntry]) -> dict[str, str]:
    """The dataset names its files by date and title, and no two filings share a date."""
    ids: dict[str, str] = {}
    for entry in manifest:
        day = entry.doc_date.isoformat()
        if day in ids:
            raise ValueError(f"{ids[day]} and {entry.id} have the same date, {day}")
        ids[day] = entry.id
    return ids


def _evidence(
    qid: str, quotes: list[tuple[str, str]], expected_doc_ids: list[str]
) -> dict[str, list[str]]:
    """Group the quotes by filing, leaving out filings that only give background.

    A filing that is expected but not quoted repeats the answer, so the first quoted filing's
    quotes are looked for in it too.
    """
    if qid in _FIRST_QUOTE_IS_ENOUGH:
        quotes = quotes[:1]
    by_doc: dict[str, list[str]] = {}
    for doc_id, text in quotes:
        if doc_id in expected_doc_ids:
            by_doc.setdefault(doc_id, []).append(text)
    if not by_doc:
        raise ValueError(f"{qid} has no quote from a filing it expects")
    first = next(iter(by_doc.values()))
    return {doc_id: by_doc.get(doc_id, first) for doc_id in expected_doc_ids}


def _convert(case: dict[str, Any], entries: dict[str, ManifestEntry]) -> EvalQuestion:
    original = case["original"]
    if "expected_doc_ids" in original:  # Q01 to Q36 were written for this repo, in this shape
        return EvalQuestion.model_validate(original)

    ids_by_date = _doc_ids_by_date(entries.values())

    def doc_id(source: str) -> str:
        return ids_by_date[PurePosixPath(source).name[:10]]

    qid = case["id"].rsplit("/", 1)[-1]
    quotes = [(doc_id(q["source"]), q["text"]) for q in original["quotes"]]
    cited = entries[quotes[0][0]]
    expected = sorted({doc_id(source) for source in case["expected_sources"]})
    fields: dict[str, Any] = {}
    if original["answer_type"] != "not_in_docs":
        fields["evidence"] = _evidence(qid, quotes, expected)
        fields["sources_needed"] = case["sources_needed"]
    elif case["expected_outcomes"] == ["report_absence"]:
        fields["absence_is_the_answer"] = True
    return EvalQuestion(
        id=qid,
        question=case["input"],
        answer=case["expected_answer"],
        difficulty=case["difficulty"].upper(),
        answer_type=original["answer_type"],
        citation_document=cited.title,
        citation_date=cited.doc_date.isoformat(),
        citation_section=original["citation_section"],
        verbatim_quote=quotes[0][1],
        changed_across_amendments=original["changed_across_amendments"],
        expected_doc_ids=expected,
        **fields,
    )


def convert_cases(
    path: Path = DEFAULT_CASES, manifest: Path = DEFAULT_MANIFEST
) -> list[EvalQuestion]:
    entries = {entry.id: entry for entry in load_manifest(manifest)}
    return [
        _convert(json.loads(line), entries)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_questions(questions: Iterable[EvalQuestion], path: Path = DEFAULT_QUESTIONS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(q.model_dump(mode="json", exclude_defaults=True), ensure_ascii=False)
        for q in questions
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_questions(
    path: Path = DEFAULT_QUESTIONS, ids: Iterable[str] | None = None
) -> list[EvalQuestion]:
    questions = [
        EvalQuestion.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if ids is not None:
        wanted = set(ids)
        missing = wanted - {q.id for q in questions}
        if missing:
            raise ValueError(f"unknown question ids: {', '.join(sorted(missing))}")
        questions = [q for q in questions if q.id in wanted]
    return questions
