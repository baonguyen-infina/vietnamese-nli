"""The two representation branches."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoModel, BitsAndBytesConfig

from vnli.lib.config.schema import StrictConfig
from vnli.sahlm.pooling import MaskedMeanPooler


class BaseBranch(nn.Module, ABC):
    """Maps one tokenized view of the pair to a vector of size ``dim``."""

    dim: int

    @abstractmethod
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor: ...


class BackboneBranch(BaseBranch):
    """Last hidden state of a Transformer followed by mean pooling."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.pooler = MaskedMeanPooler()
        self.dim = backbone.config.hidden_size

    def forward(self, input_ids, attention_mask):
        states = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.pooler(states.last_hidden_state, attention_mask)


class EncoderBranch(BackboneBranch):
    """Fully fine-tuned encoder."""

    @classmethod
    def from_pretrained(cls, name: str, revision: str | None = None) -> EncoderBranch:
        return cls(AutoModel.from_pretrained(name, revision=revision, dtype=torch.float32))


@dataclass(frozen=True)
class LoraSettings(StrictConfig):
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.15
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj")


class QLoRADecoderBranch(BackboneBranch):
    """Frozen 4-bit decoder with trainable LoRA adapters."""

    @classmethod
    def from_pretrained(cls, name: str, lora: LoraSettings, device: torch.device,
                        quantize: bool = True) -> QLoRADecoderBranch:
        options = {"dtype": torch.float32}
        if quantize:
            if device.type != "cuda":
                raise RuntimeError("4-bit decoders need a CUDA GPU. For CPU tests use "
                                   "--set model.quantize=false")
            options = {"dtype": torch.bfloat16, "device_map": {"": device},
                       "quantization_config": BitsAndBytesConfig(
                           load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)}
        backbone = AutoModel.from_pretrained(name, **options)
        backbone.config.use_cache = False
        adapter = LoraConfig(r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                             target_modules=list(lora.targets), bias="none",
                             task_type=TaskType.FEATURE_EXTRACTION)
        return cls(get_peft_model(backbone, adapter))
