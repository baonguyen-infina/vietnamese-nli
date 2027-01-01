"""Comparison features and their projection to the encoder dimension."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class RelationFeatures(nn.Module):
    """Concatenates selected comparison blocks of the two role vectors."""

    BLOCKS = {
        "premise": lambda u, v: u,
        "hypothesis": lambda u, v: v,
        "product": lambda u, v: u * v,
        "difference": lambda u, v: (u - v).abs(),
    }

    def __init__(self, blocks: Sequence[str] = tuple(BLOCKS)):
        super().__init__()
        unknown = set(blocks) - set(self.BLOCKS)
        if unknown or not blocks:
            raise ValueError(f"Invalid relation blocks {list(blocks)}; use {list(self.BLOCKS)}")
        self.blocks = tuple(blocks)

    def forward(self, premise: torch.Tensor, hypothesis: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.BLOCKS[name](premise, hypothesis) for name in self.blocks], -1)


class BottleneckProjection(nn.Sequential):
    """Compress, then expand, with GELU and dropout after both maps."""

    def __init__(self, input_dim: int, bottleneck: int, output_dim: int, dropout: float):
        super().__init__(nn.Linear(input_dim, bottleneck), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(bottleneck, output_dim), nn.GELU(), nn.Dropout(dropout))


class DirectProjection(nn.Sequential):
    """Single-layer capacity control."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float):
        super().__init__(nn.Linear(input_dim, output_dim), nn.GELU(), nn.Dropout(dropout))
