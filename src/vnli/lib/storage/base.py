from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from vnli.lib.config.schema import StorageConfig


class BaseArtifactStore(ABC):
    """Keeps finished runs somewhere that outlives the GPU machine."""

    EXCLUDED = ("resume.pt", ".*.tmp", "stored_at.txt")

    def check(self, run_id: str) -> None:
        """Fail before training when publishing would fail after it."""

    def restore(self, run_id: str, run_dir: Path) -> bool:
        """Fetch a finished run if it is stored; return whether it was."""
        return False

    @abstractmethod
    def upload(self, run_dir: Path) -> str:
        """Store a run and return its location."""


class LocalStore(BaseArtifactStore):
    """Artifacts stay in the output directory (or the mounted volume)."""

    def upload(self, run_dir: Path) -> str:
        return str(run_dir)


class StoreFactory:
    @staticmethod
    def create(config: StorageConfig) -> BaseArtifactStore:
        if config.backend == "none":
            return LocalStore()
        if config.backend == "huggingface":
            from vnli.lib.storage.huggingface import HuggingFaceStore

            return HuggingFaceStore(private=config.private)
        raise ValueError(f"Unknown storage backend: {config.backend!r}")
