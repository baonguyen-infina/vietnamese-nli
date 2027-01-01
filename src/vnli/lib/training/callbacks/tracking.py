from __future__ import annotations

from vnli.lib.tracking.base import BaseTracker
from vnli.lib.training.callbacks.base import Callback


class TrackingCallback(Callback):
    """Sends training curves to the experiment tracker."""

    def __init__(self, tracker: BaseTracker, every_steps: int = 10):
        self.tracker, self.every_steps = tracker, every_steps

    def on_step_end(self, trainer, loss) -> None:
        if trainer.state.step % self.every_steps == 0:
            self.tracker.log({"train/loss": loss,
                              "train/learning_rate": trainer.scheduler.get_last_lr()[0]},
                             step=trainer.state.step)

    def on_evaluate(self, trainer, metrics, improved) -> None:
        self.tracker.log({f"dev/{name}": value for name, value in metrics.items()},
                         step=trainer.state.step)
