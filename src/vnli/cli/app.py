"""Entry point of the ``vnli`` command."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import vnli.grip
import vnli.sahlm  # noqa: F401  (importing a method package registers it)
from vnli.cli.base import BaseCommand
from vnli.cli.experiments import (
    AnalyzeCommand,
    AuditCommand,
    BenchmarkCommand,
    EvaluateCommand,
    MatrixCommand,
    PromptCommand,
    PullCommand,
    TrainCommand,
)
from vnli.cli.preflight import PreflightCommand
from vnli.cli.project import (
    DoctorCommand,
    FetchCommand,
    PackCommand,
    ReportCommand,
    SubmitCommand,
)
from vnli.lib.paths import ProjectPaths
from vnli.lib.runtime.environment import EnvironmentFile


class Application:
    COMMANDS: tuple[type[BaseCommand], ...] = (
        DoctorCommand, PreflightCommand, TrainCommand, MatrixCommand, EvaluateCommand,
        BenchmarkCommand, AuditCommand, AnalyzeCommand, PullCommand, PromptCommand, ReportCommand,
        FetchCommand, PackCommand, SubmitCommand)

    def __init__(self, paths: ProjectPaths | None = None):
        self.paths = paths or ProjectPaths()
        self.parser = argparse.ArgumentParser(
            prog="vnli", description="Vietnamese NLI experiments: GRIP and SAHLM")
        subparsers = self.parser.add_subparsers(dest="command", required=True)
        self.commands: dict[str, BaseCommand] = {}
        for command_class in self.COMMANDS:
            command = command_class(self.paths)
            command.configure(subparsers.add_parser(command.name, help=command.help))
            self.commands[command.name] = command

    def run(self, arguments: Sequence[str] | None = None) -> int:
        args = self.parser.parse_args(arguments)
        EnvironmentFile.load(self.paths.root / ".env")
        return self.commands[args.command].execute(args)


def main() -> None:
    """Console-script hook; packaging requires a function here."""
    sys.exit(Application().run())


if __name__ == "__main__":
    main()
