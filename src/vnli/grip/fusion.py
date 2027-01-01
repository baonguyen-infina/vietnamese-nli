"""Adds the relation vector to CLS, whose coefficient is always one."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class BaseResidualFusion(nn.Module, ABC):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    @abstractmethod
    def forward(self, cls: torch.Tensor, relation: torch.Tensor) -> torch.Tensor: ...


class GatedResidualFusion(BaseResidualFusion):
    """h = c + sigmoid(W[c; r] + b) * LayerNorm(r)."""

    def __init__(self, dim: int, gate_bias: float = -1.0):
        super().__init__(dim)
        self.gate = nn.Linear(2 * dim, dim)
        nn.init.constant_(self.gate.bias, gate_bias)

    def compute_gate(self, cls: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate(torch.cat([cls, relation], dim=-1)))

    def combine(self, cls: torch.Tensor, relation: torch.Tensor,
                gate: torch.Tensor) -> torch.Tensor:
        return cls + gate * self.norm(relation)

    def forward(self, cls, relation):
        return self.combine(cls, relation, self.compute_gate(cls, relation))


class UngatedResidualFusion(BaseResidualFusion):
    """h = c + LayerNorm(r)."""

    def forward(self, cls, relation):
        return cls + self.norm(relation)
