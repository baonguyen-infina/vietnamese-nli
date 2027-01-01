"""Typed experiment configuration. Unknown keys are rejected instead of ignored."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any


class StrictConfig:
    """Mixin that builds a dataclass from a mapping and rejects misspelled keys."""

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]):
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} keys: {unknown}. Known: {sorted(known)}")
        return cls(**values)


@dataclass(frozen=True)
class DatasetSpec(StrictConfig):
    """Pinned source and expected size of one dataset."""

    name: str
    max_length: int
    counts: dict[str, int]
    files: dict[str, str] = field(default_factory=dict)
    source: str = ""
    revision: str = ""


@dataclass(frozen=True)
class TrainingConfig(StrictConfig):
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    decay_bias_and_norm: bool = True
    warmup_ratio: float = 0.05
    batch_size: int = 16
    eval_batch_size: int = 16
    gradient_accumulation: int = 1
    epochs: int = 10
    max_steps: int | None = None
    eval_every_steps: int | None = None  # None evaluates after every epoch
    resume_every_steps: int | None = None  # extra saves between epoch ends
    patience: int = 3  # 0 disables early stopping
    max_grad_norm: float = 1.0
    precision: str = "bf16"
    eval_precision: str = "fp32"
    padding: str = "longest"
    num_workers: int = 2
    ema_decay: float | None = None  # None disables EMA
    ema_start_step: int = 100

    def __post_init__(self) -> None:
        for name in ("batch_size", "eval_batch_size", "gradient_accumulation", "epochs"):
            if getattr(self, name) < 1:
                raise ValueError(f"training.{name} must be at least 1")
        for name in ("max_steps", "eval_every_steps", "resume_every_steps"):
            if getattr(self, name) is not None and getattr(self, name) < 1:
                raise ValueError(f"training.{name} must be at least 1 or null")
        if self.precision not in {"bf16", "fp32"} or self.eval_precision not in {"bf16", "fp32"}:
            raise ValueError("precision must be 'bf16' or 'fp32'")
        if self.padding not in {"longest", "max_length"}:
            raise ValueError("training.padding must be 'longest' or 'max_length'")
        if self.ema_decay is not None and not 0.0 < self.ema_decay < 1.0:
            raise ValueError("training.ema_decay must be between 0 and 1")


@dataclass(frozen=True)
class TrackingConfig(StrictConfig):
    backend: str = "none"
    project: str = "vietnamese-nli"
    every_steps: int = 10


@dataclass(frozen=True)
class StorageConfig(StrictConfig):
    backend: str = "none"
    private: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything that determines one run."""

    name: str
    method: str
    dataset: str
    seed: int
    max_length: int
    model: dict[str, Any]
    training: TrainingConfig
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    limit: int | None = None  # keeps only the first N examples of each split
    label: str = ""

    @property
    def run_id(self) -> str:
        suffix = "-smoke" if self.limit else ""
        return f"{self.method}-{self.name}-{self.dataset}-s{self.seed}{suffix}"

    @property
    def display_name(self) -> str:
        return self.label or self.name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> ExperimentConfig:
        data = dict(values)
        data["training"] = TrainingConfig.from_mapping(data["training"])
        data["tracking"] = TrackingConfig.from_mapping(data.get("tracking") or {})
        data["storage"] = StorageConfig.from_mapping(data.get("storage") or {})
        return cls(**data)

    def fingerprint(self) -> str:
        """Hash of the settings that influence the result (not where it is logged)."""
        relevant = self.to_dict()
        for key in ("tracking", "storage", "label"):
            relevant.pop(key)
        relevant["training"].pop("num_workers")
        payload = json.dumps(relevant, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]
