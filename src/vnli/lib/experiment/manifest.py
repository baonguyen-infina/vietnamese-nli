"""Record of what produced a run: config, data, source code and environment."""
from __future__ import annotations

import hashlib
import json
import platform
import uuid
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from vnli.lib.config.schema import ExperimentConfig
from vnli.lib.io import AtomicWriter


@dataclass
class RunManifest:
    run_id: str
    config: dict
    config_fingerprint: str
    data_fingerprints: dict[str, str]
    source_fingerprint: str
    environment: dict[str, str] = field(default_factory=dict)
    trained: bool = False
    tracking_id: str = ""  # kept on resume, new after --restart

    FILENAME = "manifest.json"
    PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "scikit-learn")

    @classmethod
    def create(cls, config: ExperimentConfig, data: dict[str, str]) -> RunManifest:
        environment = {"python": platform.python_version()}
        for package in cls.PACKAGES:
            try:
                environment[package] = version(package)
            except PackageNotFoundError:
                environment[package] = "not installed"
        return cls(config.run_id, config.to_dict(), config.fingerprint(), data,
                   cls.hash_source(), environment,
                   tracking_id=f"{config.run_id}-{uuid.uuid4().hex[:8]}")

    @staticmethod
    def hash_source() -> str:
        package = Path(__file__).resolve().parents[2]
        digest = hashlib.sha256()
        for path in sorted(package.rglob("*.py")):
            digest.update(str(path.relative_to(package)).encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    @property
    def experiment(self) -> ExperimentConfig:
        return ExperimentConfig.from_dict(self.config)

    def save(self, run_dir: Path) -> None:
        AtomicWriter.json(Path(run_dir) / self.FILENAME, asdict(self))

    @classmethod
    def load(cls, run_dir: Path) -> RunManifest:
        path = Path(run_dir) / cls.FILENAME
        if not path.exists():
            raise FileNotFoundError(f"No run found at {run_dir}")
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def assert_resumable(self, other: RunManifest) -> None:
        """Refuse to mix two different experiments in one run directory."""
        for name in ("config_fingerprint", "data_fingerprints"):
            if getattr(self, name) != getattr(other, name):
                raise RuntimeError(f"Run {self.run_id} already exists with a different {name}. "
                                   "Use --restart to discard it, or change the config name.")
