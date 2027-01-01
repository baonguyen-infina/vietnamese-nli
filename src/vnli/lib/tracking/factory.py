from __future__ import annotations

from vnli.lib.config.schema import ExperimentConfig
from vnli.lib.tracking.base import BaseTracker, NullTracker


class TrackerFactory:
    @staticmethod
    def create(config: ExperimentConfig) -> BaseTracker:
        if config.tracking.backend == "none":
            return NullTracker()
        if config.tracking.backend == "wandb":
            from vnli.lib.tracking.wandb import WandbTracker

            return WandbTracker(config)
        raise ValueError(f"Unknown tracking backend: {config.tracking.backend!r}")
