"""Phase 0 smoke test: the package imports, settings have their documented defaults."""

from pathlib import Path

import pytest

import credit_agreement_rag
from credit_agreement_rag.cli import main
from credit_agreement_rag.models import ManifestEntry
from credit_agreement_rag.settings import Settings


def test_version() -> None:
    assert credit_agreement_rag.__version__ == "0.1.0"


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CRA_TOP_K", "CRA_ANSWER_MODEL", "CRA_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert s.top_k == 8
    assert s.chunk_words == 400
    assert s.chunk_overlap_words == 60
    assert s.embedding_model == "nomic-ai/nomic-embed-text-v1.5"
    assert s.answer_model == "claude-opus-5-5"
    assert s.index_dir == Path("data/index")


def test_settings_env_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRA_TOP_K", "5")
    assert Settings(_env_file=None).top_k == 5


def test_manifest_entry_url() -> None:
    entry = ManifestEntry(
        id="base",
        title="Term Loan Credit and Security Agreement",
        doc_date="2021-08-05",
        accession="0000709283-21-000041",
        filename="a101quantum-termloancredit.htm",
        expect_text="term loan credit and security agreement",
    )
    assert entry.url == (
        "https://www.sec.gov/Archives/edgar/data/709283/000070928321000041/"
        "a101quantum-termloancredit.htm"
    )


def test_cli_help_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
