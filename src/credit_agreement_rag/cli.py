"""The cra command: index (phase 4), ask (phase 5) and eval (phase 6)."""

from __future__ import annotations

import sys

from pydantic import BaseModel
from pydantic_settings import CliApp, CliSubCommand

from credit_agreement_rag.chunking import FixedWindowChunker
from credit_agreement_rag.corpus import DEFAULT_LOCK, DEFAULT_MANIFEST, load_manifest
from credit_agreement_rag.embedding import FastEmbedEmbedder
from credit_agreement_rag.parsing import HtmlParser
from credit_agreement_rag.pipeline import CorpusError, IndexStats, build_index
from credit_agreement_rag.settings import Settings
from credit_agreement_rag.store import NumpyVectorStore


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


class Cra(BaseModel):
    """Question answering over the Quantum Corp term loan filings."""

    index: CliSubCommand[IndexCmd]

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


def main(argv: list[str] | None = None) -> None:
    CliApp.run(Cra, cli_args=argv if argv is not None else sys.argv[1:])
