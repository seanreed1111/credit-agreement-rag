"""The committed eval set matches the workbook and the manifest."""

from collections import Counter
from pathlib import Path

import pytest

from credit_agreement_rag.corpus import load_manifest
from credit_agreement_rag.evalset import (
    convert_workbook,
    doc_id_for,
    expected_doc_ids,
    load_questions,
)

QUESTIONS = Path("evals/questions.jsonl")


@pytest.fixture(scope="module")
def questions():
    return load_questions(QUESTIONS)


def test_36_questions_with_expected_splits(questions) -> None:
    assert len(questions) == 36
    assert [q.id for q in questions] == [f"Q{i:02d}" for i in range(1, 37)]
    assert Counter(q.difficulty for q in questions) == {"EASY": 13, "MEDIUM": 8, "HARD": 15}
    assert Counter(q.answer_type for q in questions) == {
        "static": 20,
        "changed": 13,
        "not_in_docs": 3,
    }


def test_every_expected_doc_id_is_in_the_manifest(questions) -> None:
    manifest_ids = {e.id for e in load_manifest(Path("corpus/documents.toml"))}
    for q in questions:
        assert set(q.expected_doc_ids) <= manifest_ids, q.id


def test_answerable_questions_have_quote_and_docs(questions) -> None:
    answerable = [q for q in questions if q.answerable]
    assert len(answerable) == 33
    assert all(q.verbatim_quote and q.expected_doc_ids for q in answerable)


def test_committed_jsonl_matches_workbook(questions) -> None:
    assert convert_workbook() == questions


def test_hand_overrides(questions) -> None:
    by_id = {q.id: q for q in questions}
    assert by_id["Q17"].expected_doc_ids == ["a04", "a10", "a15", "a16"]
    assert {"a10", "a15", "a16"} <= set(by_id["Q26"].expected_doc_ids)
    assert "base" in by_id["Q29"].expected_doc_ids
    assert "agency" in by_id["Q32"].expected_doc_ids
    assert set(by_id["Q33"].expected_doc_ids) == {"waiver", "a16"}
    assert by_id["Q34"].expected_doc_ids == []


def test_static_conformed_copy_accepts_every_version() -> None:
    cited = "Sixteenth Amendment, Exhibit A (conformed credit agreement, redline)"
    assert expected_doc_ids("Q99", cited, "static") == ["a03", "a04", "a10", "a15", "a16", "base"]
    assert expected_doc_ids("Q99", cited, "changed") == ["a16"]
    assert expected_doc_ids("Q99", "Sixteenth Amendment", "static") == ["a16"]


def test_doc_id_for() -> None:
    assert doc_id_for("(none)") is None
    assert doc_id_for("Third Amendment, Exhibit A (conformed credit agreement, redline)") == "a03"
    with pytest.raises(ValueError):
        doc_id_for("Some other contract")


def test_load_subset(questions) -> None:
    subset = load_questions(QUESTIONS, ids=["Q23", "Q01"])
    assert [q.id for q in subset] == ["Q01", "Q23"]
    with pytest.raises(ValueError, match="Q99"):
        load_questions(QUESTIONS, ids=["Q99"])
