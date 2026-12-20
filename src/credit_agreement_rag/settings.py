"""App settings from CRA_* environment variables or an optional .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CRA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    chunk_words: int = 400
    chunk_overlap_words: int = 60
    top_k: int = 8
    answer_model: str = "claude-opus-5-5"
    answer_effort: str = "medium"
    judge_model: str = "claude-opus-5-5"
    judge_effort: str = "low"
    eval_max_concurrency: int = 4

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"
