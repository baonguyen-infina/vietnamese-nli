from __future__ import annotations

from vnli.lib.training import BaseTrainer


class GripTrainer(BaseTrainer):
    """Full encoder fine-tuning. MSD lives in the head and EMA in a shared callback."""
