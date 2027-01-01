from __future__ import annotations

import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from vnli.lib.config.schema import TrainingConfig


class OptimizerFactory:
    """AdamW with linear warmup and decay."""

    NO_DECAY = ("bias", "LayerNorm.weight", "layer_norm.weight")

    def __init__(self, config: TrainingConfig):
        self.config = config

    def create(self, model: nn.Module, total_steps: int):
        parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        decay, no_decay = [], []
        for name, parameter in parameters:
            exempt = not self.config.decay_bias_and_norm and any(
                term in name for term in self.NO_DECAY)
            (no_decay if exempt else decay).append(parameter)
        groups = [{"params": decay, "weight_decay": self.config.weight_decay}]
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(groups, lr=self.config.learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(total_steps * self.config.warmup_ratio), total_steps)
        return optimizer, scheduler
