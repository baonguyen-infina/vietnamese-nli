"""Hybrid model and its single-branch baselines."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from vnli.lib.data.labels import LabelSchema
from vnli.lib.modeling import BaseNLIModel, ModelOutput
from vnli.sahlm.branches import BaseBranch
from vnli.sahlm.fusion import BaseFusion


class ClassifierHead(nn.Sequential):
    """Three hidden layers (768, 256, 64), Xavier-initialized."""

    WIDTHS = (768, 256, 64)

    def __init__(self, input_dim: int, dropout: float):
        layers: list[nn.Module] = []
        for width in self.WIDTHS:
            layers += [nn.Dropout(dropout), nn.Linear(input_dim, width), nn.ReLU()]
            input_dim = width
        super().__init__(*layers, nn.Dropout(dropout), nn.Linear(input_dim, LabelSchema.SIZE))
        for module in self:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)


class BaseSahlmModel(BaseNLIModel):
    """Adds cross-entropy to the logits computed by a subclass."""

    def forward(self, batch: Mapping[str, torch.Tensor]) -> ModelOutput:
        logits = self.score(batch)
        labels = batch.get("labels")
        return ModelOutput(logits, None if labels is None
                           else F.cross_entropy(logits.float(), labels))

    def score(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError


class SahlmModel(BaseSahlmModel):
    def __init__(self, encoder: BaseBranch, decoder: BaseBranch, fusion: BaseFusion,
                 classifier: nn.Module):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.fusion, self.classifier = fusion, classifier

    def score(self, batch):
        return self.classifier(self.fusion(*self.branches(batch)))

    def branches(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.encoder(batch["encoder_input_ids"], batch["encoder_attention_mask"]),
                self.decoder(batch["decoder_input_ids"], batch["decoder_attention_mask"]))

    def representations(self, batch):
        encoder, decoder = self.branches(batch)
        values = {"encoder": encoder, "decoder": decoder, "pair": self.fusion(encoder, decoder)}
        attention = self.fusion.attention(encoder, decoder)
        return values if attention is None else {**values, "branch_attention": attention}


class EncoderOnlyModel(BaseSahlmModel):
    """Encoder with the classification head defined by its own architecture."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def score(self, batch):
        return self.encoder(input_ids=batch["encoder_input_ids"],
                            attention_mask=batch["encoder_attention_mask"]).logits


class DecoderOnlyModel(BaseSahlmModel):
    """QLoRA decoder, mean pooling and one linear layer."""

    def __init__(self, decoder: BaseBranch):
        super().__init__()
        self.decoder = decoder
        self.classifier = nn.Linear(decoder.dim, LabelSchema.SIZE)

    def score(self, batch):
        return self.classifier(self.decoder(batch["decoder_input_ids"],
                                            batch["decoder_attention_mask"]))

    def representations(self, batch):
        return {"pair": self.decoder(batch["decoder_input_ids"],
                                     batch["decoder_attention_mask"])}
