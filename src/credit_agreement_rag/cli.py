"""The cra command: index (phase 4), ask (phase 5) and eval (phase 6)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliPositionalArg, CliSubCommand

from credit_agreement_rag.answering import ClaudeAnswerer
from credit_agreement_rag.chunking import FixedWindowChunker
from credit_agreement_rag.corpus import DEFAULT_LOCK, DEFAULT_MANIFEST, load_manifest
from credit_agreement_rag.embedding import FastEmbedEmbedder
from credit_agreement_rag.evalset import DEFAULT_QUESTIONS, load_questions
from credit_agreement_rag.evaluation import EvalConfig, run_eval, summary_markdown, write_results
from credit_agreement_rag.judging import ClaudeJudge
from credit_agreement_rag.models import AnswerResult, ScoredChunk
from credit_agreement_rag.parsing import HtmlParser
from credit_agreement_rag.pipeline import CorpusError, IndexStats, build_index, index_meta, retrieve
from credit_agreement_rag.settings import Settings
from credit_agreement_rag.store import IndexMismatchError, IndexNotFoundError, NumpyVectorStore

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic


def _fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def format_index_stats(stats: IndexStats) -> str:
    lines = [f"{'doc':<8}{'words':>10}{'chunks':>8}"]
    lines += [f"{d.doc_id:<8}{d.words:>10,}{d.chunks:>8,}" for d in stats.docs]
    lines.append(f"{'total':<8}{stats.total_words:>10,}{stats.total_chunks:>8,}")
    return "\n".join(lines)


class IndexCmd(BaseModel):
    """Parse data/raw/, chunk, embed locally and save data/index/."""

    async def cli_cmd(self) -> None:
        settings = Settings()
        print(
            f"Embedding with {settings.embedding_model} on CPU. "
            "The first run downloads the model (about 0.52 GB)."
        )
        try:
            stats = await build_index(
                load_manifest(DEFAULT_MANIFEST),
                parser=HtmlParser(),
                chunker=FixedWindowChunker(settings.chunk_words, settings.chunk_overlap_words),
                embedder=FastEmbedEmbedder(settings.embedding_model),
                store=NumpyVectorStore(),
                raw_dir=settings.raw_dir,
                index_dir=settings.index_dir,
                lock_path=DEFAULT_LOCK,
                chunk_words=settings.chunk_words,
                chunk_overlap_words=settings.chunk_overlap_words,
            )
        except CorpusError as exc:
            _fail(str(exc))
            return
        print(format_index_stats(stats))
        print(f"Saved {settings.index_dir}/")


async def load_index(settings: Settings) -> tuple[FastEmbedEmbedder, NumpyVectorStore]:
    """The embedder and a store loaded from data/index/, or exit with a clear message."""
    embedder = FastEmbedEmbedder(settings.embedding_model)
    store = NumpyVectorStore()
    try:
        expected = index_meta(
            embedder, settings.chunk_words, settings.chunk_overlap_words, DEFAULT_LOCK
        )
        await store.load(settings.index_dir, expected)
    except (CorpusError, IndexNotFoundError, IndexMismatchError) as exc:
        _fail(str(exc))
    return embedder, store


def make_anthropic_client() -> AsyncAnthropic:
    from anthropic import AsyncAnthropic  # imported lazily: tests never need credentials

    # Zero-argument client: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
    return AsyncAnthropic()


def format_answer(result: AnswerResult, hits: list[ScoredChunk]) -> str:
    by_id = {h.chunk.chunk_id: h.chunk for h in hits}
    lines: list[str] = []
    if result.answer is None:
        lines.append(f"No answer ({result.status}): {result.error}")
    else:
        lines.append(result.answer.answer)
        if result.answer.not_in_documents:
            lines.append("(The model says the documents don't contain this.)")
        if result.answer.citations:
            lines.append("")
            lines.append("Citations:")
            for cid in result.answer.citations:
                c = by_id[cid]
                lines.append(
                    f"  {cid}  {c.title}, {c.doc_date.isoformat()}, {c.section_label or '-'}"
                )
    lines.append("")
    lines.append("Top chunks: " + ", ".join(f"{h.chunk.chunk_id} ({h.score:.3f})" for h in hits))
    served = f"served by {result.model_served}" if result.model_served else ""
    lines.append(
        f"{served}, {result.input_tokens:,} in / {result.output_tokens:,} out tokens, "
        f"{result.latency_s:.1f} s".lstrip(", ")
    )
    if result.invalid_citations:
        lines.append(f"Dropped {result.invalid_citations} citation(s) not among the excerpts.")
    return "\n".join(lines)


class AskCmd(BaseModel):
    """Answer one question from the index, with citations. Calls Claude (billed)."""

    question: CliPositionalArg[str]

    async def cli_cmd(self) -> None:
        settings = Settings()
        embedder, store = await load_index(settings)
        hits = await retrieve(self.question, embedder=embedder, store=store, k=settings.top_k)
        answerer = ClaudeAnswerer(
            make_anthropic_client(), model=settings.answer_model, effort=settings.answer_effort
        )
        result = await answerer.answer(self.question, hits)
        print(format_answer(result, hits))


RESULTS_DIR = Path("evals/results")


class EvalCmd(BaseModel):
    """Run the 36-question eval and write evals/results/. Calls Claude (billed)."""

    repeats: int = Field(1, ge=1, description="run every question N times and report means")
    ids: list[str] | None = Field(None, description="only these questions, e.g. Q01,Q23")

    async def cli_cmd(self) -> None:
        settings = Settings()
        try:
            questions = load_questions(DEFAULT_QUESTIONS, ids=self.ids)
        except ValueError as exc:
            _fail(str(exc))
            return
        embedder, store = await load_index(settings)
        client = make_anthropic_client()
        config = EvalConfig(
            top_k=settings.top_k,
            max_concurrency=settings.eval_max_concurrency,
            repeats=self.repeats,
            price_input_per_mtok=settings.price_input_per_mtok,
            price_output_per_mtok=settings.price_output_per_mtok,
            settings=settings.model_dump(mode="json"),
        )
        run = await run_eval(
            questions,
            embedder=embedder,
            store=store,
            answerer=ClaudeAnswerer(
                client, model=settings.answer_model, effort=settings.answer_effort
            ),
            judge=ClaudeJudge(client, model=settings.judge_model, effort=settings.judge_effort),
            config=config,
        )
        json_path, md_path = write_results(run, RESULTS_DIR)
        print(summary_markdown(run).split("## Per question")[0].rstrip())
        print(f"\nWrote {json_path} and {md_path}")


class Cra(BaseModel):
    """Question answering over the Quantum Corp term loan filings."""

    index: CliSubCommand[IndexCmd]
    ask: CliSubCommand[AskCmd]
    eval: CliSubCommand[EvalCmd]

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


def main(argv: list[str] | None = None) -> None:
    CliApp.run(Cra, cli_args=argv if argv is not None else sys.argv[1:])
