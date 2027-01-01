from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from vnli.grip.analysis import GateInterventionAnalyzer
from vnli.grip.heads import LinearHead, MultiSampleDropoutHead
from vnli.grip.model import GripModel
from vnli.grip.readouts import ReadoutFactory
from vnli.grip.trainer import GripTrainer
from vnli.lib.config.schema import StrictConfig
from vnli.lib.data import PairCollator
from vnli.lib.evaluation import BaseAnalyzer
from vnli.lib.modeling import BaseMethod, MethodRegistry


@dataclass(frozen=True)
class GripModelConfig(StrictConfig):
    encoder: str
    revision: str | None = None
    readout: dict[str, Any] = field(default_factory=lambda: {"type": "grip"})
    dropout: float = 0.1
    label_smoothing: float = 0.02
    msd_rates: list[float] = field(default_factory=list)  # empty disables MSD


@MethodRegistry.register
class GripMethod(BaseMethod):
    name = "grip"
    trainer_class = GripTrainer

    @cached_property
    def options(self) -> GripModelConfig:
        return GripModelConfig.from_mapping(self.config.model)

    @cached_property
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(self.options.encoder,
                                             revision=self.options.revision)

    def build_model(self, device: torch.device) -> GripModel:
        options = self.options
        encoder = AutoModel.from_pretrained(options.encoder, revision=options.revision,
                                            dtype=torch.float32, add_pooling_layer=False)
        dim = encoder.config.hidden_size
        head = (MultiSampleDropoutHead(dim, options.label_smoothing, options.msd_rates)
                if options.msd_rates else
                LinearHead(dim, options.label_smoothing, options.dropout))
        readout = ReadoutFactory.create(dim, options.dropout, options.readout)
        return GripModel(encoder, readout, head, self.tokenizer.sep_token_id).to(device)

    def build_collator(self) -> PairCollator:
        return PairCollator(self.tokenizer, self.config.max_length,
                            self.config.training.padding)

    def analyzers(self) -> dict[str, BaseAnalyzer]:
        readout = self.options.readout
        gated = readout["type"] == "grip" and readout.get("gated", True)
        return {"gate": GateInterventionAnalyzer()} if gated else {}
