"""The cra command. Subcommands are added phase by phase: index, ask, eval."""

from __future__ import annotations

from pydantic import BaseModel
from pydantic_settings import CliApp


class Cra(BaseModel):
    """Question answering over the Quantum Corp term loan filings."""

    def cli_cmd(self) -> None:
        CliApp.print_help(self)


def main(argv: list[str] | None = None) -> None:
    CliApp.run(Cra, cli_args=argv)
