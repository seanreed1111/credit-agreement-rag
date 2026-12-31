"""Convert the cases copied from rag-source-datasets into evals/questions.jsonl.

    uv run python scripts/convert_eval_cases.py

Run it after taking a newer copy (see evals/source/SOURCE.md). Both files are committed.
"""

from credit_agreement_rag.evalset import (
    DEFAULT_CASES,
    DEFAULT_QUESTIONS,
    convert_cases,
    write_questions,
)

if __name__ == "__main__":
    questions = convert_cases(DEFAULT_CASES)
    write_questions(questions, DEFAULT_QUESTIONS)
    print(f"Wrote {len(questions)} questions to {DEFAULT_QUESTIONS}")
