"""Where a list of ``vnli`` commands is executed."""
from __future__ import annotations

import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from vnli.lib.paths import ProjectPaths


class CommandExecutor:
    """Thin wrapper over subprocess; tests replace it with a recorder."""

    def run(self, command: Sequence[str], env: Mapping[str, str] | None = None) -> None:
        subprocess.run(list(command), check=True, env=None if env is None else dict(env))


class BaseRuntime(ABC):
    """Strategy for executing CLI argument lists on a machine."""

    def __init__(self, paths: ProjectPaths, options: Mapping, executor: CommandExecutor):
        self.paths, self.options, self.executor = paths, dict(options), executor

    @abstractmethod
    def submit(self, jobs: Sequence[Sequence[str]]) -> None:
        """Execute each argument list, for example ``["train", "--config", ...]``."""


class LocalRuntime(BaseRuntime):
    def submit(self, jobs: Sequence[Sequence[str]]) -> None:
        for job in jobs:
            self.executor.run([sys.executable, "-m", "vnli.cli.app", *job])


class RuntimeFactory:
    """Reads ``configs/runtime/<name>.yaml`` and builds the matching runtime."""

    @staticmethod
    def create(name: str, paths: ProjectPaths, overrides: Mapping | None = None,
               executor: CommandExecutor | None = None) -> BaseRuntime:
        from vnli.lib.runtime.colab import ColabRuntime
        from vnli.lib.runtime.modal import ModalRuntime

        path: Path = paths.configs / "runtime" / f"{name}.yaml"
        if not path.exists():
            known = sorted(item.stem for item in path.parent.glob("*.yaml"))
            raise ValueError(f"Unknown runtime {name!r}. Choose from {known}")
        options = yaml.safe_load(path.read_text(encoding="utf-8"))
        options.update({k: v for k, v in (overrides or {}).items() if v is not None})
        backends = {"local": LocalRuntime, "colab": ColabRuntime, "modal": ModalRuntime}
        return backends[options.pop("backend")](paths, options, executor or CommandExecutor())
