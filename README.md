# credit-agreement-rag

A question-answering system over a real, heavily amended private credit agreement, with an eval that measures where plain RAG breaks.

## Why this exists

Private credit loans are not signed once and left alone. The Quantum Corp term loan used here was signed in August 2021 and amended sixteen times by June 2026, plus waivers and a change of agent. To know what the loan says today, a lender reads the latest "conformed copy": the full agreement with every deleted word struck through and every new word inserted, all in one marked-up document. Older filings still say the old thing.

A plain search-and-answer pipeline can't tell a struck-out interest margin from the current one, or the original maturity date from the extended one. This project builds that plain pipeline on purpose, scores it on 36 questions with known answers, and reports where it fails, so each later version can show a measured improvement instead of a claim.

## Tech stack at a glance

| Piece | Version | Why it's here |
|---|---|---|
| Python | 3.13 (3.12+ supported), managed with uv | Fast, locked, reproducible installs |
| Claude Opus 5.5 (`anthropic` SDK) | 2.23.0 | Answers from retrieved excerpts with chunk citations, and grades answers in the eval (planned, phase 5 and 6) |
| fastembed + nomic-embed-text-v1.5 | 0.10.0 | Free local embeddings on a laptop CPU, no API key (planned, phase 4) |
| numpy | 2.5.5 | Brute-force vector search over about 2,000 chunks in milliseconds (planned, phase 4) |
| beautifulsoup4 + lxml | 4.15.0 / 6.2.1 | Turns SEC EDGAR HTML exhibits into text blocks (planned, phase 3) |
| httpx2 | 2.18.1 | Async, rate-limited download of the 19 filings from EDGAR (planned, phase 1) |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | Typed data models, `CRA_*` settings and the `cra` command line |
| pydantic-evals | 2.83.0 | Runs the 36-question eval and aggregates scores (planned, phase 6) |
| ruff / ty / pytest | 0.17.8 / 1.5.0 / 9.2.0 | Lint and format, type checks, tests |
| gitleaks / zizmor | 8.30.1 / 1.33.1 | Block committed secrets; audit the CI workflow itself |
| beads (`bd`) | 1.4.0 | One issue per build phase, so `bd ready` shows what's next |

## The eval set

`evals/questions.jsonl` holds 36 questions about the loan, each with a gold answer, a difficulty (13 easy, 8 medium, 15 hard), an answer type (20 whose answer never changed, 13 whose answer changed across amendments, 3 the documents can't answer), the source document and section, and a verbatim quote. It is converted from `evals/source/quantum_eval_questions_v2.xlsx` by `scripts/convert_eval_xlsx.py`, which also lists the filings a correct citation may come from.

## Status

In progress. v1 is built in eight phases, one pull request each. This README grows with them: how it works, setup and usage, and the baseline score table arrive as their phases land.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
uv sync
```

### Get the filings

The 19 filings are listed in `corpus/documents.toml` and are not stored in this repo. SEC asks every client to identify itself, so set a User-Agent with your contact details, then download:

```bash
export EDGAR_USER_AGENT="credit-agreement-rag/0.1 Your Name you@example.com"
uv run python scripts/download_edgar.py
```

The script stays at 5 requests a second (SEC's limit is 10), retries rate limits and server errors, and stops at the first file that is not the expected exhibit. It saves `data/raw/<id>.htm` and records each file's sha256 in `corpus/manifest.lock.json`, so anyone can confirm they have the same bytes. Re-running skips files that already match; `--force` refetches them.

### Build the index

```bash
uv run cra index
```

This parses every downloaded filing into text blocks, cuts them into 400-word chunks with 60 words of overlap, embeds each chunk on your CPU with nomic-embed-text-v1.5 (the first run downloads the model, about 0.52 GB) and saves the vectors to `data/index/`. It prints the words and chunks per filing. v1 keeps struck redline text on purpose; see "Why this exists".

### Ask a question

`cra ask` calls Claude, which is billed to your Anthropic account. Sign in once with `ant auth login`, or set `ANTHROPIC_API_KEY`.

```bash
uv run cra ask "What is the current Maturity Date?"
```

It embeds the question, retrieves the top 8 chunks and sends them to Claude Opus 5.5, which must return a structured answer that cites the chunk ids it used, or say the documents don't contain the answer. The command prints the answer, each citation's document, date and section, the retrieved chunk ids, and which model served the answer (a declined request is rerun on Anthropic's fallback model in the same call).

## Development

```bash
uv sync
uv run pytest -q
uv run ruff check && uv run ruff format --check
uv run ty check
uvx pre-commit@4.7.0 install   # gitleaks on every commit
```

CI runs ruff, ty, pytest, gitleaks and zizmor on every pull request. Fake secrets in tests must contain `FAKEFAKEFAKE`; `.gitleaks.toml` allows only those.

## License

MIT, see [LICENSE](LICENSE). The SEC filings this project reads are public records and are not stored in this repo.
