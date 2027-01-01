"""Readouts compared in the thesis. Each maps token states to one pair vector."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from vnli.grip.fusion import GatedResidualFusion, UngatedResidualFusion
from vnli.grip.pooling import (
    AttentiveScorer,
    BasePooler,
    MeanPooler,
    RoleAttentivePooler,
    SharedScorerPooler,
)
from vnli.grip.relation import BottleneckProjection, DirectProjection, RelationFeatures
from vnli.lib.modeling import Registry


class BaseReadout(nn.Module, ABC):
    @abstractmethod
    def forward(self, states: torch.Tensor, premise: torch.Tensor,
                hypothesis: torch.Tensor) -> torch.Tensor:
        """``states[:, 0]`` is CLS; the masks select the content tokens of each role."""

    def details(self, states: torch.Tensor, premise: torch.Tensor,
                hypothesis: torch.Tensor) -> dict[str, torch.Tensor]:
        """Intermediate values kept for figures."""
        return {}


class GripReadout(BaseReadout):
    """Role pooling, explicit comparison, projection, then residual fusion with CLS."""

    POOLERS: Registry[type[BasePooler]] = Registry("pooler", {
        "attentive": RoleAttentivePooler, "shared": SharedScorerPooler, "mean": MeanPooler})

    def __init__(self, dim: int, dropout: float, pooling: str = "attentive",
                 features: Sequence[str] = tuple(RelationFeatures.BLOCKS),
                 bottleneck: int | None = 128, gated: bool = True, gate_bias: float = -1.0):
        super().__init__()
        self.pooler = self.POOLERS.get(pooling)(dim)
        self.features = RelationFeatures(features)
        width = dim * len(features)
        self.projection = (DirectProjection(width, dim, dropout) if bottleneck is None
                           else BottleneckProjection(width, bottleneck, dim, dropout))
        self.fusion = GatedResidualFusion(dim, gate_bias) if gated else UngatedResidualFusion(dim)

    def relate(self, states, premise, hypothesis) -> torch.Tensor:
        return self.projection(self.features(*self.pooler(states, premise, hypothesis)))

    def forward(self, states, premise, hypothesis):
        return self.fusion(states[:, 0], self.relate(states, premise, hypothesis))

    def details(self, states, premise, hypothesis):
        relation = self.relate(states, premise, hypothesis)
        details = {"relation": relation, **self.pooler.attention(states, premise, hypothesis)}
        if isinstance(self.fusion, GatedResidualFusion):
            details["gate"] = self.fusion.compute_gate(states[:, 0], relation)
        return details


class ClsMlpReadout(BaseReadout):
    """Parameter-matched control that only sees CLS."""

    def __init__(self, dim: int, dropout: float, hidden: int = 1345):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(hidden, dim))
        self.fusion = UngatedResidualFusion(dim)

    def forward(self, states, premise, hypothesis):
        cls = states[:, 0]
        return self.fusion(cls, self.transform(cls))


class TapClsReadout(BaseReadout):
    """Parameter-matched control: one attention pool over both sentences together."""

    def __init__(self, dim: int, dropout: float, bottleneck: int = 214,
                 gate_bias: float = -1.0):
        super().__init__()
        self.scorer = AttentiveScorer(dim)
        self.projection = BottleneckProjection(2 * dim, bottleneck, dim, dropout)
        self.fusion = GatedResidualFusion(dim, gate_bias)

    def forward(self, states, premise, hypothesis):
        cls = states[:, 0]
        pooled = self.scorer(states, premise | hypothesis)
        return self.fusion(cls, self.projection(torch.cat([cls, pooled], dim=-1)))


class ReadoutFactory:
    REGISTRY: Registry[type[BaseReadout]] = Registry("readout", {
        "grip": GripReadout, "cls_mlp": ClsMlpReadout, "tap_cls": TapClsReadout})

    @classmethod
    def create(cls, dim: int, dropout: float, options: dict[str, Any]) -> BaseReadout:
        options = dict(options)
        return cls.REGISTRY.get(options.pop("type"))(dim, dropout, **options)
