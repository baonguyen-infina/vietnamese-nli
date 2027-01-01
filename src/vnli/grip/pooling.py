"""Pools premise and hypothesis tokens of a jointly encoded pair."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class RoleMasks:
    """Content positions in ``<s> premise </s></s> hypothesis </s>``."""

    def __init__(self, separator_id: int):
        self.separator_id = separator_id

    def __call__(self, input_ids: torch.Tensor,
                 attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        separators = input_ids.eq(self.separator_id)
        if not separators.any(dim=1).all():
            raise ValueError("Every encoded pair must contain a separator token")
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        boundary = separators.int().argmax(dim=1, keepdim=True)
        content = attention_mask.bool() & ~separators & positions.gt(0)
        return content & positions.lt(boundary), content & positions.gt(boundary)


class AttentiveScorer(nn.Module):
    """Softmax-weighted sum over masked positions; an empty mask gives a zero vector."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)

    def weights(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(states).squeeze(-1).float()
        weights = scores.masked_fill(~mask, -1e4).softmax(dim=-1) * mask
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = self.weights(states, mask)
        return torch.bmm(weights.to(states.dtype).unsqueeze(1), states).squeeze(1)


class BasePooler(nn.Module, ABC):
    """Maps token states to one vector per role."""

    @abstractmethod
    def forward(self, states: torch.Tensor, premise: torch.Tensor,
                hypothesis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def attention(self, states: torch.Tensor, premise: torch.Tensor,
                  hypothesis: torch.Tensor) -> dict[str, torch.Tensor]:
        """Token weights of each role, if the pooler learns any."""
        return {}


class RoleAttentivePooler(BasePooler):
    """A separate scorer for each role (GRIP)."""

    def __init__(self, dim: int):
        super().__init__()
        self.premise = AttentiveScorer(dim)
        self.hypothesis = AttentiveScorer(dim)

    def forward(self, states, premise, hypothesis):
        return self.premise(states, premise), self.hypothesis(states, hypothesis)

    def attention(self, states, premise, hypothesis):
        return {"premise_attention": self.premise.weights(states, premise),
                "hypothesis_attention": self.hypothesis.weights(states, hypothesis)}


class SharedScorerPooler(BasePooler):
    """One scorer for both roles; each role is still normalized on its own."""

    def __init__(self, dim: int):
        super().__init__()
        self.scorer = AttentiveScorer(dim)

    def forward(self, states, premise, hypothesis):
        return self.scorer(states, premise), self.scorer(states, hypothesis)

    def attention(self, states, premise, hypothesis):
        return {"premise_attention": self.scorer.weights(states, premise),
                "hypothesis_attention": self.scorer.weights(states, hypothesis)}


class MeanPooler(BasePooler):
    """Parameter-free mean of each role."""

    def __init__(self, dim: int):
        super().__init__()

    def forward(self, states, premise, hypothesis):
        return self._mean(states, premise), self._mean(states, hypothesis)

    @staticmethod
    def _mean(states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(states.dtype).unsqueeze(-1)
        return (states * weights).sum(1) / weights.sum(1).clamp_min(1.0)
