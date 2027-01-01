"""Fusions without attention."""
from __future__ import annotations

import torch
from torch import nn

from vnli.sahlm.fusion.base import BaseFusion, FusionFactory


@FusionFactory.register("concat")
class ConcatFusion(BaseFusion):
    """ReLU(W[e; d])."""

    def __init__(self, encoder_dim: int, decoder_dim: int, dropout: float):
        super().__init__(encoder_dim, decoder_dim, dropout)
        self.output = nn.Sequential(nn.Dropout(dropout),
                                    nn.Linear(encoder_dim + decoder_dim, encoder_dim),
                                    nn.ReLU(), nn.Dropout(dropout))

    def forward(self, encoder, decoder):
        return self.output(torch.cat([encoder, decoder], dim=-1))


@FusionFactory.register("weighted_sum")
class WeightedSumFusion(BaseFusion):
    """One learned scalar balances the branches."""

    def __init__(self, encoder_dim: int, decoder_dim: int, dropout: float):
        super().__init__(encoder_dim, decoder_dim, dropout)
        self.project_decoder = self.decoder_projection(decoder_dim, encoder_dim)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.output = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder_dim, encoder_dim),
                                    nn.ReLU())

    def forward(self, encoder, decoder):
        weight = torch.sigmoid(self.alpha)
        return self.output(weight * encoder + (1 - weight) * self.project_decoder(decoder))


@FusionFactory.register("gated")
class GatedFusion(BaseFusion):
    """Gated multimodal unit: z * tanh(W_e e) + (1 - z) * tanh(W_d d)."""

    def __init__(self, encoder_dim: int, decoder_dim: int, dropout: float):
        super().__init__(encoder_dim, decoder_dim, dropout)
        self.encoder_map = nn.Linear(encoder_dim, encoder_dim, bias=False)
        self.decoder_map = nn.Linear(decoder_dim, encoder_dim, bias=False)
        self.gate = nn.Linear(encoder_dim + decoder_dim, encoder_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoder, decoder):
        gate = torch.sigmoid(self.gate(torch.cat([encoder, decoder], dim=-1)))
        return self.dropout(gate * torch.tanh(self.encoder_map(encoder))
                            + (1 - gate) * torch.tanh(self.decoder_map(decoder)))
