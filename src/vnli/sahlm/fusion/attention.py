"""Attention over the two branch vectors."""
from __future__ import annotations

import math
from abc import abstractmethod

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from vnli.sahlm.fusion.base import BaseFusion, FusionFactory


@FusionFactory.register("self_attention")
class SelfAttentionFusion(BaseFusion):
    """One pre-norm Transformer layer over [e, d], followed by their mean (SAHLM)."""

    def __init__(self, encoder_dim: int, decoder_dim: int, dropout: float, heads: int = 8,
                 feedforward: int = 512):
        super().__init__(encoder_dim, decoder_dim, dropout)
        self.project_decoder = self.decoder_projection(decoder_dim, encoder_dim)
        self.input_norm = nn.LayerNorm(encoder_dim)
        self.layer = nn.TransformerEncoderLayer(encoder_dim, heads, feedforward, dropout,
                                                batch_first=True, norm_first=True)
        self.output = nn.Sequential(nn.LayerNorm(encoder_dim),
                                    nn.Linear(encoder_dim, encoder_dim), nn.ReLU(),
                                    nn.Dropout(dropout))

    def forward(self, encoder, decoder):
        tokens = torch.stack([encoder, self.project_decoder(decoder)], dim=1)
        return self.output(self.layer(self.input_norm(tokens)).mean(dim=1))

    def attention(self, encoder, decoder):
        tokens = torch.stack([encoder, self.project_decoder(decoder)], dim=1)
        states = self.layer.norm1(self.input_norm(tokens))
        return self.layer.self_attn(states, states, states, need_weights=True,
                                    average_attn_weights=False)[1]


class BranchAttentionFusion(BaseFusion):
    """Encoder query attends to the memory [e, d], with a residual connection.

    The memory needs both branches: with the decoder as its only entry, softmax always
    returns 1 and the output would no longer depend on the encoder. The residual keeps a
    direct path for the encoder even when attention prefers the decoder.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, dropout: float, heads: int = 8,
                 key_value_heads: int | None = None):
        super().__init__(encoder_dim, decoder_dim, dropout)
        key_value_heads = key_value_heads or heads
        if encoder_dim % heads or heads % key_value_heads:
            raise ValueError("heads must divide the encoder dimension and be a multiple of "
                             "key_value_heads")
        self.heads, self.key_value_heads = heads, key_value_heads
        self.head_dim = encoder_dim // heads
        self.attention_dropout = dropout
        self.project_decoder = self.decoder_projection(decoder_dim, encoder_dim)
        self.input_norm = nn.LayerNorm(encoder_dim)
        self.query = nn.Linear(encoder_dim, encoder_dim)
        self.key = nn.Linear(encoder_dim, self.head_dim * key_value_heads)
        self.value = nn.Linear(encoder_dim, self.head_dim * key_value_heads)
        self.output = nn.Sequential(nn.LayerNorm(encoder_dim), nn.Dropout(dropout),
                                    nn.Linear(encoder_dim, encoder_dim), nn.ReLU(),
                                    nn.Dropout(dropout))

    def forward(self, encoder, decoder):
        query, key, value = self.project(encoder, decoder)
        attended = self.attend(query, key, value).transpose(1, 2).flatten(1)
        return self.output(encoder + attended)

    def project(self, encoder: torch.Tensor, decoder: torch.Tensor):
        """Return query, key and value shaped (batch, heads, length, head_dim)."""
        memory = self.input_norm(torch.stack([encoder, self.project_decoder(decoder)], dim=1))
        repeat = self.heads // self.key_value_heads
        query = self._split(self.query(memory[:, :1]), self.heads)
        key = self._split(self.key(memory), self.key_value_heads)
        value = self._split(self.value(memory), self.key_value_heads)
        return (query, key.repeat_interleave(repeat, dim=1),
                value.repeat_interleave(repeat, dim=1))

    def weights(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return (query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)).softmax(dim=-1)

    def attention(self, encoder, decoder):
        query, key, _ = self.project(encoder, decoder)
        return self.weights(query, key)

    def _split(self, states: torch.Tensor, heads: int) -> torch.Tensor:
        return states.unflatten(-1, (heads, self.head_dim)).transpose(1, 2)

    @abstractmethod
    def attend(self, query: torch.Tensor, key: torch.Tensor,
               value: torch.Tensor) -> torch.Tensor: ...


@FusionFactory.register("cross_attention")
class CrossAttentionFusion(BranchAttentionFusion):
    """Explicit multi-head attention."""

    def attend(self, query, key, value):
        weights = self.weights(query, key)
        return F.dropout(weights, self.attention_dropout, self.training) @ value


@FusionFactory.register("grouped_query_attention")
class GroupedQueryAttentionFusion(CrossAttentionFusion):
    """Cross-attention in which groups of query heads share keys and values."""

    def __init__(self, encoder_dim: int, decoder_dim: int, dropout: float, heads: int = 8,
                 key_value_heads: int = 4):
        super().__init__(encoder_dim, decoder_dim, dropout, heads, key_value_heads)


@FusionFactory.register("flash_attention")
class FlashAttentionFusion(BranchAttentionFusion):
    """The same function as cross-attention, computed by the fused SDPA kernels.

    The flash kernel needs half precision on CUDA; other cases use the listed fallbacks.
    """

    KERNELS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def attend(self, query, key, value):
        with sdpa_kernel(self.KERNELS):
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=self.attention_dropout if self.training else 0.0)
