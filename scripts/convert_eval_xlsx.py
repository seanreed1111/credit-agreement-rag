"""Convert evals/source/quantum_eval_questions_v2.xlsx into evals/questions.jsonl.

    uv run python scripts/convert_eval_xlsx.py

Run once; the JSONL is committed. It adds expected_doc_ids (manifest ids a correct citation
may come from) to every question.
"""

from credit_agreement_rag.evalset import (
    DEFAULT_QUESTIONS,
    DEFAULT_WORKBOOK,
    convert_workbook,
    write_questions,
)

if __name__ == "__main__":
    questions = convert_workbook(DEFAULT_WORKBOOK)
    write_questions(questions, DEFAULT_QUESTIONS)
    print(f"Wrote {len(questions)} questions to {DEFAULT_QUESTIONS}")
