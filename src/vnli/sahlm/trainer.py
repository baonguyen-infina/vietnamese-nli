from __future__ import annotations

from vnli.lib.training import BaseTrainer


class SahlmTrainer(BaseTrainer):
    """Jointly trains the encoder, LoRA adapters, fusion and classifier."""
