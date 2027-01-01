from __future__ import annotations

from typing import Any

from vnli.lib.training.callbacks.base import Callback


class EarlyStoppingCallback(Callback):
    """Stops after ``patience`` consecutive dev evaluations without improvement."""

    def __init__(self, patience: int):
        self.patience = patience
        self.stale = 0

    def on_evaluate(self, trainer, metrics, improved) -> None:
        self.stale = 0 if improved else self.stale + 1
        if self.patience and self.stale >= self.patience:
            trainer.state.should_stop = True

    def state_dict(self) -> dict[str, Any]:
        return {"stale": self.stale}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.stale = state["stale"]
