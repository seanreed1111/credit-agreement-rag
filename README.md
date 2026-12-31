# credit-agreement-rag

A question-answering system over a real, heavily amended private credit agreement, with an eval that measures where plain RAG breaks.

## Why this exists

Private credit loans are not signed once and left alone. The Quantum Corp term loan used here was signed in August 2021 and amended sixteen times by June 2026, plus waivers and a change of agent. To know what the loan says today, a lender reads the latest "conformed copy": the full agreement with every deleted word struck through and every new word inserted, all in one marked-up document. Older filings still say the old thing.

A plain search-and-answer pipeline can't tell a struck-out interest margin from the current one, or the original maturity date from the extended one. This project builds that plain pipeline on purpose, scores it on 91 questions with known answers, and reports where it fails, so each later version can show a measured improvement instead of a claim.

## Tech stack at a glance

| Piece | Version | Why it's here |
|---|---|---|
| Python | 3.13 (3.12+ supported), managed with uv | Fast, locked, reproducible installs |
| Claude Opus 5.5 (`anthropic` SDK) | 2.23.0 | Answers from retrieved excerpts with chunk citations, and grades answers in the eval |
| fastembed + nomic-embed-text-v1.5 | 0.10.0 | Free local embeddings on a laptop CPU, no API key |
| numpy | 2.5.5 | Brute-force vector search over an estimated 2,000 chunks in milliseconds |
| beautifulsoup4 + lxml | 4.15.0 / 6.2.1 | Turns SEC EDGAR HTML exhibits into text blocks |
| httpx2 | 2.18.1 | Async, rate-limited download of the 19 filings from EDGAR |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | Typed data models, `CRA_*` settings and the `cra` command line |
| pydantic-evals | 2.83.0 | Runs the 91-question eval and aggregates scores |
| ruff / ty / pytest | 0.17.8 / 1.5.0 / 9.2.0 | Lint and format, type checks, tests |
| gitleaks / zizmor | 8.30.1 / 1.33.1 | Block committed secrets; audit the CI workflow itself |
| beads (`bd`) | 1.4.0 | One issue per build phase, so `bd ready` shows what's next |

## How it works

```mermaid
flowchart LR
  edgar([SEC EDGAR]) -->|download_edgar.py, run once| raw[(data/raw: 19 filings)]
  raw -->|cra index| parse[parse HTML to blocks] --> chunk[400-word chunks + header] --> embed[nomic-embed-text-v1.5 on CPU] --> idx[(data/index)]
  q([question]) --> qe[embed question] --> top[top 8 chunks] --> claude[Claude Opus 5.5: answer + chunk citations]
  idx --> top
  claude --> ask([cra ask: printed answer])
  claude --> judge[Claude judge vs gold answer + exact quote checks] --> report([cra eval: JSON + Markdown report])
```

- **Index** (once, free): every filing is parsed into text blocks, cut into overlapping 400-word chunks with a `[document | date | section]` header, embedded locally and saved.
- **Ask**: the question is embedded, the 8 closest chunks are sent to Claude as tagged excerpts, and Claude returns an answer with the chunk ids it relied on, or says the documents don't contain it.
- **Eval**: the same path runs for all 91 questions; a Claude judge grades each answer against the gold answer, and exact-quote checks score retrieval and citations separately, so a miss can be traced to retrieval or to the answer.

Each stage sits behind a small `typing.Protocol` (`Parser`, `Chunker`, `Embedder`, `VectorStore`, `Answerer`, `Judge`), so v2 can swap one piece and measure the difference.

## The eval set

`evals/questions.jsonl` holds 91 questions about the loan, and together they cite all 19 filings. Each has a gold answer, a difficulty (18 easy, 27 medium, 46 hard), an answer type (51 whose answer never changed, 31 whose answer changed across amendments, 9 the documents can't answer), the source document and section, and the exact words that prove the answer.

The questions are written and reviewed in [rag-source-datasets](https://github.com/seanreed1111/rag-source-datasets). This repo keeps a copy from one fixed commit, recorded with its hash in [`evals/source/SOURCE.md`](evals/source/SOURCE.md), and `scripts/convert_eval_cases.py` turns it into `evals/questions.jsonl`.

**How retrieval and citations are scored.** For Q01 to Q36, a hit means that one gold quote is in the chunks. Q37 to Q91 name the quotes needed from each filing. A filing counts when all of its quotes are in its own chunks. For 8 questions, such as listing every step of the liquidity covenant, a hit takes several filings at once.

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

### Run the eval

`cra eval` calls Claude for every answer and every grade. A full run is estimated at about $6.60 and 13 minutes at concurrency 4; the report replaces those estimates with measured tokens and cost.

```bash
uv run cra eval                    # all 91 questions
uv run cra eval --ids Q01,Q23      # a cheap subset while iterating
uv run cra eval --repeats 3        # every question 3 times, reporting means (3x the cost)
```

It writes `evals/results/<UTC timestamp>-<commit>.json` (every answer, citation, score, token count, latency and the model that served it) and a `.md` summary: overall accuracy, then accuracy, retrieval hit and citation hit by difficulty and by answer type, abstentions, refusals and cost.

## Baseline

Planned: the first full run will be committed as `evals/results/baseline-v1.json` and its score table will go here. The expectation, not a target: easy questions whose answer never changed should mostly pass, while changed answers and the redline questions (Q23, Q25, Q26, Q27) should mostly fail. That gap is what v2 is for.

### Configuration

Settings come from `CRA_*` environment variables or a `.env` file: `CRA_DATA_DIR` (`data`), `CRA_EMBEDDING_MODEL` (`nomic-ai/nomic-embed-text-v1.5`), `CRA_CHUNK_WORDS` (`400`), `CRA_CHUNK_OVERLAP_WORDS` (`60`), `CRA_TOP_K` (`8`), `CRA_ANSWER_MODEL` (`claude-opus-5-5`), `CRA_ANSWER_EFFORT` (`medium`), `CRA_JUDGE_MODEL` (`claude-opus-5-5`), `CRA_JUDGE_EFFORT` (`low`), `CRA_EVAL_MAX_CONCURRENCY` (`4`), and the prices used for the cost line, `CRA_PRICE_INPUT_PER_MTOK` (`4.0`) and `CRA_PRICE_OUTPUT_PER_MTOK` (`20.0`). Changing the embedding model or chunk sizes means re-running `cra index`; the saved index refuses to load otherwise.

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
