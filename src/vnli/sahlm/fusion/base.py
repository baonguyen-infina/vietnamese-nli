from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn

from vnli.lib.modeling import Registry


class BaseFusion(nn.Module, ABC):
    """Combines both branch vectors into one vector of the encoder size.

    Contract: the output depends on, and sends gradients to, both inputs.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, dropout: float):
        super().__init__()
        self.output_dim = encoder_dim

    @abstractmethod
    def forward(self, encoder: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor: ...

    def attention(self, encoder: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor | None:
        """Weights (batch, heads, queries, [encoder, decoder]), if the mechanism has any."""
        return None

    @staticmethod
    def decoder_projection(decoder_dim: int, encoder_dim: int) -> nn.Linear:
        projection = nn.Linear(decoder_dim, encoder_dim, bias=False)
        nn.init.xavier_uniform_(projection.weight)
        return projection


class FusionFactory:
    REGISTRY: Registry[type[BaseFusion]] = Registry("fusion")

    @classmethod
    def register(cls, name: str):
        def decorate(fusion: type[BaseFusion]) -> type[BaseFusion]:
            cls.REGISTRY.register(name, fusion)
            return fusion

        return decorate

    @classmethod
    def create(cls, encoder_dim: int, decoder_dim: int, dropout: float,
               options: dict[str, Any]) -> BaseFusion:
        options = dict(options)
        return cls.REGISTRY.get(options.pop("type"))(encoder_dim, decoder_dim, dropout,
                                                     **options)
