from __future__ import annotations

import torch
from torch import nn


class MaskedMeanPooler(nn.Module):
    """Mean of non-padding tokens, computed in FP32."""

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        states = states.float()
        weights = mask.to(states.dtype).unsqueeze(-1)
        return (states * weights).sum(1) / weights.sum(1).clamp_min(1.0)
