from __future__ import annotations

from typing import Any

from vnli.lib.io import AtomicWriter
from vnli.lib.training.callbacks.base import Callback


class HistoryCallback(Callback):
    """Keeps the loss curve in ``train_history.csv``, independent of any online tracker."""

    def __init__(self, every_steps: int = 10):
        self.every_steps = every_steps
        self.rows: list[dict[str, float]] = []

    def on_step_end(self, trainer, loss) -> None:
        if trainer.state.step % self.every_steps == 0:
            self.rows.append({"step": trainer.state.step, "epoch": trainer.state.epoch,
                              "loss": loss,
                              "learning_rate": trainer.scheduler.get_last_lr()[0]})

    def on_evaluate(self, trainer, metrics, improved) -> None:
        if self.rows:
            AtomicWriter.csv(trainer.run_dir / "train_history.csv", self.rows)

    def state_dict(self) -> dict[str, Any]:
        return {"rows": self.rows}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rows = state["rows"]
