# Where the eval questions come from

`quantum_term_loan_eval_cases.jsonl` is a byte-for-byte copy of one file from [rag-source-datasets](https://github.com/seanreed1111/rag-source-datasets), where the questions are written and reviewed. Change a question there, not here.

- Repository: https://github.com/seanreed1111/rag-source-datasets
- Commit: `cf8c1b2df2f057dcec88a7eb933f26ba834bbc64`
- Path there: `datasets/quantum-term-loan/eval_cases.jsonl`
- sha256: `0f3a9b62453eb5c073aa676162cb355daaff418f7745007562acb6b1f5585a76`

`tests/test_evalset.py` checks the hash, and that `evals/questions.jsonl` is what this file converts to.

To take a newer version, copy the file from the new commit, then update the commit and the hash above and convert again:

```bash
COMMIT=cf8c1b2df2f057dcec88a7eb933f26ba834bbc64
curl -fsSL -o evals/source/quantum_term_loan_eval_cases.jsonl \
  "https://raw.githubusercontent.com/seanreed1111/rag-source-datasets/$COMMIT/datasets/quantum-term-loan/eval_cases.jsonl"
sha256sum evals/source/quantum_term_loan_eval_cases.jsonl
uv run python scripts/convert_eval_cases.py
```
