from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from vnli.grip.heads import BaseHead
from vnli.grip.pooling import RoleMasks
from vnli.grip.readouts import BaseReadout
from vnli.lib.modeling import BaseNLIModel, ModelOutput


class GripModel(BaseNLIModel):
    """Encoder, readout and classification head; any readout can be plugged in."""

    def __init__(self, encoder: nn.Module, readout: BaseReadout, head: BaseHead,
                 separator_id: int):
        super().__init__()
        self.encoder, self.readout, self.head = encoder, readout, head
        self.masks = RoleMasks(separator_id)

    def encode(self, batch: Mapping[str, torch.Tensor]):
        states = self.encoder(input_ids=batch["input_ids"],
                              attention_mask=batch["attention_mask"]).last_hidden_state
        return states, *self.masks(batch["input_ids"], batch["attention_mask"])

    def representations(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        encoded = self.encode(batch)
        return {"cls": encoded[0][:, 0], "pair": self.readout(*encoded),
                **self.readout.details(*encoded)}

    def forward(self, batch: Mapping[str, torch.Tensor]) -> ModelOutput:
        return self.head(self.readout(*self.encode(batch)), batch.get("labels"))
