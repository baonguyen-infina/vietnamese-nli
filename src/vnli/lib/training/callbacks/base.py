from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vnli.lib.training.trainer import BaseTrainer


class Callback:
    """Training extension. Every hook is optional."""

    def on_train_start(self, trainer: BaseTrainer) -> None: ...

    def on_step_end(self, trainer: BaseTrainer, loss: float) -> None: ...

    def on_evaluate(self, trainer: BaseTrainer, metrics: dict[str, float],
                    improved: bool) -> None: ...

    def evaluation_weights(self, trainer: BaseTrainer) -> AbstractContextManager[None]:
        """Temporarily replace the weights used for evaluation and selection."""
        return nullcontext()

    def ready_for_selection(self) -> bool:
        """Return False while the evaluation weights are not meaningful yet."""
        return True

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None: ...
