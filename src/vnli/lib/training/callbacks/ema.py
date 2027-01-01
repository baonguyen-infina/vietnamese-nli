from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch

from vnli.lib.training.callbacks.base import Callback


class EMACallback(Callback):
    """Exponential moving average of trainable weights, started from the initial weights.

    The shadow copy stays at theta_0 until ``start_step``; that step applies the first
    update. Evaluation, selection and the saved checkpoint all use the shadow weights.
    """

    def __init__(self, decay: float, start_step: int):
        self.decay, self.start_step = decay, start_step
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {}

    @staticmethod
    def _parameters(trainer):
        return ((n, p) for n, p in trainer.model.named_parameters() if p.requires_grad)

    def on_train_start(self, trainer) -> None:
        self.shadow = {name: p.detach().clone() for name, p in self._parameters(trainer)}

    @torch.no_grad()
    def on_step_end(self, trainer, loss) -> None:
        if trainer.state.step < self.start_step:
            return
        for name, parameter in self._parameters(trainer):
            self.shadow[name].mul_(self.decay).add_(parameter, alpha=1.0 - self.decay)
        self.updates += 1

    def ready_for_selection(self) -> bool:
        return self.updates > 0

    @contextmanager
    def evaluation_weights(self, trainer):
        if not self.ready_for_selection():
            yield
            return
        live = {name: p.detach().clone() for name, p in self._parameters(trainer)}
        self._copy(trainer, self.shadow)
        try:
            yield
        finally:
            self._copy(trainer, live)

    @torch.no_grad()
    def _copy(self, trainer, source: dict[str, torch.Tensor]) -> None:
        for name, parameter in self._parameters(trainer):
            parameter.copy_(source[name])

    def state_dict(self) -> dict[str, Any]:
        return {"updates": self.updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.updates = state["updates"]
        for name, tensor in self.shadow.items():
            tensor.copy_(state["shadow"][name])
