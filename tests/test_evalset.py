"""The committed eval set matches its source copy and the manifest."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from credit_agreement_rag.corpus import load_manifest, sha256_file
from credit_agreement_rag.evalset import (
    DEFAULT_CASES,
    convert_cases,
    load_questions,
    write_questions,
)

QUESTIONS = Path("evals/questions.jsonl")


@pytest.fixture(scope="module")
def questions():
    return load_questions(QUESTIONS)


def test_91_questions_with_expected_splits(questions) -> None:
    assert [q.id for q in questions] == [f"Q{i:02d}" for i in range(1, 92)]
    assert Counter(q.difficulty for q in questions) == {"EASY": 18, "MEDIUM": 27, "HARD": 46}
    assert Counter(q.answer_type for q in questions) == {
        "static": 51,
        "changed": 31,
        "not_in_docs": 9,
    }


def test_source_copy_matches_the_recorded_hash() -> None:
    recorded = DEFAULT_CASES.with_name("SOURCE.md").read_text(encoding="utf-8")
    assert re.findall(r"^- sha256: `([0-9a-f]{64})`$", recorded, re.M) == [
        sha256_file(DEFAULT_CASES)
    ]


def test_committed_jsonl_is_what_the_source_converts_to(tmp_path: Path) -> None:
    write_questions(convert_cases(), tmp_path / "questions.jsonl")
    assert (tmp_path / "questions.jsonl").read_bytes() == QUESTIONS.read_bytes()


def test_first_36_questions_are_unchanged_records() -> None:
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()[:36]
    cases = DEFAULT_CASES.read_text(encoding="utf-8").splitlines()[:36]
    assert [json.loads(line) for line in lines] == [json.loads(c)["original"] for c in cases]


def test_source_files_map_to_the_right_manifest_ids(questions) -> None:
    """Q01 to Q36 name their filings both ways, so they check the lookup by date."""
    ids = {e.doc_date.isoformat(): e.id for e in load_manifest()}
    lines = DEFAULT_CASES.read_text(encoding="utf-8").splitlines()[:36]
    for q, line in zip(questions, lines, strict=False):
        sources = json.loads(line)["expected_sources"]
        assert sorted(ids[Path(s).name[:10]] for s in sources) == q.expected_doc_ids, q.id


def test_every_expected_doc_id_is_in_the_manifest(questions) -> None:
    manifest_ids = {e.id for e in load_manifest()}
    for q in questions:
        assert set(q.expected_doc_ids) <= manifest_ids, q.id


def test_answerable_questions_have_quotes_and_docs(questions) -> None:
    answerable = [q for q in questions if q.answerable]
    assert len(answerable) == 82
    assert all(q.verbatim_quote and q.expected_doc_ids for q in answerable)
    for q in answerable[33:]:
        assert sorted(q.evidence) == q.expected_doc_ids, q.id
        assert all(quotes and all(quotes) for quotes in q.evidence.values()), q.id


def test_which_questions_need_every_filing_or_accept_an_absence(questions) -> None:
    assert [q.id for q in questions if q.sources_needed == "all"] == [
        *("Q38", "Q43", "Q44", "Q50", "Q55", "Q61"),
        *("Q64", "Q68", "Q69", "Q73", "Q78", "Q85"),
    ]
    assert [q.id for q in questions if q.absence_is_the_answer] == ["Q90", "Q91"]


def test_evidence_is_grouped_by_filing(questions) -> None:
    by_id = {q.id: q for q in questions}
    # Either redline proves it. The original agreement's old level is only background.
    assert by_id["Q37"].evidence == {"a03": ["6.00:1.00"], "a04": ["6.00:1.00"]}
    # The Fifteenth repeats the Tenth's margin, so the same quotes are looked for in both.
    assert by_id["Q65"].evidence["a10"] == by_id["Q65"].evidence["a15"]
    assert len(by_id["Q65"].evidence["a10"]) == 2
    # The effective date is in one quote; the recital only backs it up.
    assert len(by_id["Q56"].evidence["a16"]) == 1
    assert len(by_id["Q43"].evidence) == 8
    assert by_id["Q01"].evidence == by_id["Q86"].evidence == {}


def test_load_subset(questions) -> None:
    subset = load_questions(QUESTIONS, ids=["Q23", "Q01"])
    assert [q.id for q in subset] == ["Q01", "Q23"]
    with pytest.raises(ValueError, match="Q99"):
        load_questions(QUESTIONS, ids=["Q99"])
