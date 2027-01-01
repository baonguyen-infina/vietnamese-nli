from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from vnli.lib.config.schema import ExperimentConfig
from vnli.lib.tracking.base import BaseTracker


class WandbTracker(BaseTracker):
    """Weights & Biases. Reusing the run id continues the same curve after a resume."""

    def __init__(self, config: ExperimentConfig, tracking_id: str):
        import wandb

        self._wandb = wandb
        self._run = wandb.init(
            project=config.tracking.project, entity=os.environ.get("WANDB_ENTITY") or None,
            id=tracking_id, name=config.run_id,
            group=f"{config.method}-{config.name}", tags=[config.method, config.dataset],
            config=config.to_dict(), resume="allow")

    def log(self, values: dict[str, float], step: int) -> None:
        self._run.log(values, step=step)

    def summarize(self, values: dict[str, Any]) -> None:
        self._run.summary.update(values)

    def upload(self, files: list[Path]) -> None:
        artifact = self._wandb.Artifact(f"results-{self._run.id}", type="results")
        for path in files:
            artifact.add_file(str(path))
        self._run.log_artifact(artifact)

    def finish(self, failed: bool = False) -> None:
        self._run.finish(exit_code=int(failed))
