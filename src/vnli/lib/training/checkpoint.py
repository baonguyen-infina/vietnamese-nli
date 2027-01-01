"""Best-model weights for evaluation and full state for resuming."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from vnli.lib.io import AtomicWriter
from vnli.lib.modeling.base import BaseNLIModel


class CheckpointManager:
    """``best.pt`` holds weights only; ``resume.pt`` holds everything needed to continue."""

    def __init__(self, run_dir: Path):
        self.best_path = Path(run_dir) / "best.pt"
        self.resume_path = Path(run_dir) / "resume.pt"

    def save_best(self, model: BaseNLIModel, metadata: dict[str, Any]) -> None:
        payload = {"model": model.trainable_state(), "metadata": metadata}
        AtomicWriter.write(self.best_path, lambda path: torch.save(payload, path))

    def load_best(self, model: BaseNLIModel) -> dict[str, Any]:
        if not self.best_path.exists():
            raise FileNotFoundError(f"No selected checkpoint at {self.best_path}")
        payload = torch.load(self.best_path, map_location="cpu", weights_only=True)
        model.load_trainable_state(payload["model"])
        return payload["metadata"]

    def save_resume(self, payload: dict[str, Any]) -> None:
        AtomicWriter.write(self.resume_path, lambda path: torch.save(payload, path))

    def load_resume(self) -> dict[str, Any] | None:
        if not self.resume_path.exists():
            return None
        # Contains Python and NumPy RNG states, so only files written by this run are loaded.
        return torch.load(self.resume_path, map_location="cpu", weights_only=False)

    def clear_resume(self) -> None:
        self.resume_path.unlink(missing_ok=True)
