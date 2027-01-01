from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from vnli.lib.config.schema import StrictConfig
from vnli.lib.data import LabelSchema, PairCollator
from vnli.lib.modeling import BaseMethod, MethodRegistry
from vnli.sahlm.branches import EncoderBranch, LoraSettings, QLoRADecoderBranch
from vnli.sahlm.collator import PromptCollator, SahlmCollator
from vnli.sahlm.fusion import FusionFactory
from vnli.sahlm.model import (
    BaseSahlmModel,
    ClassifierHead,
    DecoderOnlyModel,
    EncoderOnlyModel,
    SahlmModel,
)
from vnli.sahlm.prompts import PromptFactory
from vnli.sahlm.trainer import SahlmTrainer


@dataclass(frozen=True)
class SahlmModelConfig(StrictConfig):
    """Set ``encoder`` or ``decoder`` to null for a single-branch baseline."""

    encoder: str | None = None
    encoder_revision: str | None = None
    decoder: str | None = None
    prompt: str | None = None
    fusion: dict[str, Any] | None = field(default_factory=lambda: {"type": "self_attention"})
    lora: dict[str, Any] = field(default_factory=dict)
    dropout: float = 0.15
    quantize: bool = True

    def __post_init__(self) -> None:
        if not self.encoder and not self.decoder:
            raise ValueError("SAHLM needs an encoder, a decoder, or both")
        if self.decoder and not self.prompt:
            raise ValueError("A decoder needs model.prompt (qwen, llama or gemma)")
        if self.encoder and self.decoder and not self.fusion:
            raise ValueError("A hybrid model needs model.fusion")


@MethodRegistry.register
class SahlmMethod(BaseMethod):
    name = "sahlm"
    trainer_class = SahlmTrainer

    def __init__(self, config):
        super().__init__(config)
        self.options = SahlmModelConfig.from_mapping(config.model)

    def build_model(self, device: torch.device) -> BaseSahlmModel:
        options = self.options
        if not options.decoder:
            return EncoderOnlyModel(AutoModelForSequenceClassification.from_pretrained(
                options.encoder, revision=options.encoder_revision,
                num_labels=LabelSchema.SIZE, dtype=torch.float32)).to(device)
        lora = LoraSettings.from_mapping({"dropout": options.dropout, **options.lora})
        decoder = QLoRADecoderBranch.from_pretrained(options.decoder, lora, device,
                                                     options.quantize)
        if not options.encoder:
            return DecoderOnlyModel(decoder).to(device)
        encoder = EncoderBranch.from_pretrained(options.encoder, options.encoder_revision)
        fusion = FusionFactory.create(encoder.dim, decoder.dim, options.dropout, options.fusion)
        return SahlmModel(encoder, decoder, fusion,
                          ClassifierHead(fusion.output_dim, options.dropout)).to(device)

    def build_collator(self) -> SahlmCollator:
        options, length = self.options, self.config.max_length
        padding = self.config.training.padding
        encoder = decoder = None
        if options.encoder:
            encoder = PairCollator(
                AutoTokenizer.from_pretrained(options.encoder,
                                              revision=options.encoder_revision),
                length, padding)
        if options.decoder:
            decoder = PromptCollator(AutoTokenizer.from_pretrained(options.decoder),
                                     PromptFactory.create(options.prompt, self.config.dataset),
                                     length, padding)
        return SahlmCollator(encoder, decoder)
