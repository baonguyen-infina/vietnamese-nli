"""Interface every trainable NLI model implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class BaseNLIModel(nn.Module, ABC):
    """Receives the collator's batch and returns logits in ``LabelSchema`` order."""

    @abstractmethod
    def forward(self, batch: Mapping[str, torch.Tensor]) -> ModelOutput:
        """Compute logits, and the loss when ``labels`` is present."""

    def representations(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Intermediate vectors worth keeping for later figures, one row per example."""
        return {}

    def components(self) -> dict[str, nn.Module]:
        """Named parts for parameter reports."""
        return dict(self.named_children())

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Weights changed by training. Frozen quantized weights are reloaded from the Hub."""
        return {name: parameter.detach().cpu().clone()
                for name, parameter in self.named_parameters() if parameter.requires_grad}

    def load_trainable_state(self, state: Mapping[str, torch.Tensor]) -> None:
        """Strict load: a missing, extra or misshapen tensor is an error."""
        targets = {name: p for name, p in self.named_parameters() if p.requires_grad}
        if set(targets) != set(state):
            missing = sorted(set(targets) - set(state))[:5]
            extra = sorted(set(state) - set(targets))[:5]
            raise ValueError(f"Checkpoint mismatch. Missing: {missing}. Unexpected: {extra}")
        with torch.no_grad():
            for name, parameter in targets.items():
                if parameter.shape != state[name].shape:
                    raise ValueError(f"Shape mismatch for {name}")
                parameter.copy_(state[name])
