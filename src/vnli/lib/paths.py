"""Filesystem layout of the project."""
from __future__ import annotations

import os
from pathlib import Path


class ProjectPaths:
    """Resolves project folders; ``VNLI_*`` variables override the defaults."""

    def __init__(self, root: Path | None = None):
        default_root = Path(__file__).resolve().parents[3]
        self.root = Path(root or os.environ.get("VNLI_HOME") or default_root)

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def data(self) -> Path:
        return Path(os.environ.get("VNLI_DATA_DIR") or self.root / "data")

    @property
    def outputs(self) -> Path:
        return Path(os.environ.get("VNLI_OUTPUT_DIR") or self.root / "outputs")

    @property
    def runs(self) -> Path:
        return self.outputs / "runs"

    def run(self, run_id: str) -> Path:
        if not run_id or Path(run_id).name != run_id:
            raise ValueError(f"Invalid run id: {run_id!r}")
        return self.runs / run_id
