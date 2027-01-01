from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from vnli.lib.data.labels import LabelSchema
from vnli.lib.modeling import ModelOutput


class BaseHead(nn.Module, ABC):
    """Linear classifier with a configurable dropout strategy."""

    def __init__(self, dim: int, label_smoothing: float):
        super().__init__()
        self.classifier = nn.Linear(dim, LabelSchema.SIZE)
        self.label_smoothing = label_smoothing

    @abstractmethod
    def forward(self, features: torch.Tensor,
                labels: torch.Tensor | None = None) -> ModelOutput: ...

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), labels, label_smoothing=self.label_smoothing)


class LinearHead(BaseHead):
    def __init__(self, dim: int, label_smoothing: float, dropout: float):
        super().__init__(dim, label_smoothing)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, labels=None):
        logits = self.classifier(self.dropout(features))
        return ModelOutput(logits, None if labels is None else self._loss(logits, labels))


class MultiSampleDropoutHead(BaseHead):
    """Averages the losses of several dropout masks that share one classifier."""

    def __init__(self, dim: int, label_smoothing: float, rates: Sequence[float]):
        super().__init__(dim, label_smoothing)
        self.dropouts = nn.ModuleList(nn.Dropout(rate) for rate in rates)

    def forward(self, features, labels=None):
        if not self.training:
            logits = self.classifier(features)
            return ModelOutput(logits, None if labels is None else self._loss(logits, labels))
        samples = [self.classifier(dropout(features)) for dropout in self.dropouts]
        loss = None
        if labels is not None:
            loss = torch.stack([self._loss(sample, labels) for sample in samples]).mean()
        return ModelOutput(torch.stack(samples).mean(0), loss)
