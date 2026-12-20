"""The 36-question eval set: conversion from the source workbook and loading the JSONL."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import openpyxl
from pydantic import BaseModel

DEFAULT_QUESTIONS = Path("evals/questions.jsonl")
DEFAULT_WORKBOOK = Path("evals/source/quantum_eval_questions_v2.xlsx")

Difficulty = Literal["EASY", "MEDIUM", "HARD"]
AnswerType = Literal["static", "changed", "not_in_docs"]

# Older full conformed copies. Static text reads the same in every version, so a static
# question cited to the Sixteenth Amendment's conformed copy may be answered from any of them.
CONFORMED_COPIES = ("base", "a03", "a04", "a10", "a15", "a16")

# citation_document prefix -> manifest id, checked in order (longest, most specific first).
_DOC_PREFIXES: tuple[tuple[str, str], ...] = (
    ("Term Loan Credit and Security Agreement (base)", "base"),
    ("Waiver to Term Loan Credit and Security Agreement", "waiver"),
    ("Agency Resignation", "agency"),
    ("Sixteenth Amendment", "a16"),
    ("Fifteenth Amendment", "a15"),
    ("Fourteenth Amendment", "a14"),
    ("Thirteenth Amendment", "a13"),
    ("Twelfth Amendment", "a12"),
    ("Eleventh Amendment", "a11"),
    ("Tenth Amendment", "a10"),
    ("Ninth Amendment", "a09"),
    ("Eighth Amendment", "a08"),
    ("Seventh Amendment", "a07"),
    ("Sixth Amendment", "a06"),
    ("Fifth Amendment", "a05"),
    ("Fourth Amendment", "a04"),
    ("Third Amendment", "a03"),
    ("Second Amendment", "a02"),
    ("First Amendment", "a01"),
)

# Hand overrides from the workbook's notes column.
_EXTRA_DOCS: dict[str, tuple[str, ...]] = {
    "Q26": ("a10", "a15"),  # the old margin is live text in those conformed copies
    "Q29": ("base",),  # compares base Section 6.5(d) with current 7.19
    "Q32": ("agency",),  # the agent change is in that agreement
    "Q33": ("a16",),  # its Recital A gives the conflicting date
}
_ONLY_DOCS: dict[str, tuple[str, ...]] = {
    # The Fourth Amendment Loan does not exist in the base agreement or the Third Amendment.
    "Q17": ("a04", "a10", "a15", "a16"),
}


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

    @property
    def answerable(self) -> bool:
        return self.answer_type != "not_in_docs"


def doc_id_for(citation_document: str) -> str | None:
    """Map a workbook citation_document string to a manifest id, or None for "(none)"."""
    text = citation_document.strip()
    if text in ("", "(none)"):
        return None
    for prefix, doc_id in _DOC_PREFIXES:
        if text.startswith(prefix):
            return doc_id
    raise ValueError(f"no manifest id for citation_document {citation_document!r}")


def expected_doc_ids(qid: str, citation_document: str, answer_type: str) -> list[str]:
    if qid in _ONLY_DOCS:
        return sorted(_ONLY_DOCS[qid])
    primary = doc_id_for(citation_document)
    if primary is None:
        return []
    ids = {primary}
    if answer_type == "static" and primary == "a16" and "Exhibit A" in citation_document:
        ids.update(CONFORMED_COPIES)
    ids.update(_EXTRA_DOCS.get(qid, ()))
    return sorted(ids)


def _cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def convert_workbook(path: Path = DEFAULT_WORKBOOK) -> list[EvalQuestion]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb["Questions"].iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    questions = []
    for raw in rows:
        if raw[0] is None:
            continue
        row = dict(zip(header, raw, strict=False))
        qid = _cell(row["id"])
        citation_document = _cell(row["citation_document"])
        answer_type = _cell(row["answer_type"])
        questions.append(
            EvalQuestion(
                id=qid,
                question=_cell(row["question"]),
                answer=_cell(row["answer"]),
                difficulty=_cell(row["difficulty"]),  # ty: ignore[invalid-argument-type]
                answer_type=answer_type,  # ty: ignore[invalid-argument-type]
                citation_document=citation_document,
                citation_date=_cell(row["citation_date"]) or None,
                citation_section=_cell(row["citation_section"]) or None,
                verbatim_quote=_cell(row["verbatim_quote"]),
                changed_across_amendments=_cell(row["changed_across_amendments"]) == "Y",
                expected_doc_ids=expected_doc_ids(qid, citation_document, answer_type),
            )
        )
    wb.close()
    return questions


def write_questions(questions: Iterable[EvalQuestion], path: Path = DEFAULT_QUESTIONS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(q.model_dump(mode="json"), ensure_ascii=False) for q in questions]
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
