from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseTracker(ABC):
    """Experiment tracker used as a context manager."""

    def __enter__(self) -> BaseTracker:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.finish(failed=exc_type is not None)

    @abstractmethod
    def log(self, values: dict[str, float], step: int) -> None: ...

    @abstractmethod
    def summarize(self, values: dict[str, Any]) -> None: ...

    def upload(self, files: list[Path]) -> None:
        """Attach result files to the run."""

    @abstractmethod
    def finish(self, failed: bool = False) -> None: ...


class NullTracker(BaseTracker):
    """Tracking disabled."""

    def log(self, values, step) -> None: ...

    def summarize(self, values) -> None: ...

    def finish(self, failed=False) -> None: ...
