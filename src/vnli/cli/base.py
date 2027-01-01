from __future__ import annotations

import argparse
from abc import ABC, abstractmethod

from vnli.lib.experiment import ExperimentMatrix
from vnli.lib.paths import ProjectPaths


class BaseCommand(ABC):
    """One subcommand. Subclasses declare arguments and return an exit code."""

    name: str
    help: str

    def __init__(self, paths: ProjectPaths):
        self.paths = paths

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Add command-specific arguments."""

    @abstractmethod
    def execute(self, args: argparse.Namespace) -> int: ...

    @staticmethod
    def add_grid_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", nargs="+", required=True,
                            help="YAML files or directories of YAML files")
        parser.add_argument("--dataset", nargs="+", default=list(ExperimentMatrix.DATASETS))
        parser.add_argument("--seed", nargs="+", type=int, default=list(ExperimentMatrix.SEEDS))
        parser.add_argument("--smoke", action="store_true",
                            help="48 examples and 4 updates, to check the pipeline")
        parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                            dest="overrides", help="override, e.g. training.epochs=3")
