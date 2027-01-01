"""Loads YAML experiments with ``extends`` inheritance and per-dataset overrides."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from vnli.lib.config.schema import (
    DatasetSpec,
    ExperimentConfig,
    StorageConfig,
    TrackingConfig,
    TrainingConfig,
)
from vnli.lib.paths import ProjectPaths


class ConfigLoader:
    """Merge order: ``extends`` parents, file, ``dataset_overrides``, smoke, ``--set``."""

    TOP_LEVEL = {"extends", "name", "label", "method", "model", "training", "tracking",
                 "storage", "dataset_overrides"}
    SMOKE = {"training": {"max_steps": 4, "eval_every_steps": 2, "resume_every_steps": 2,
                          "ema_start_step": 1},
             "tracking": {"backend": "none", "every_steps": 1}, "storage": {"backend": "none"}}
    SMOKE_LIMIT = 48

    def __init__(self, paths: ProjectPaths | None = None):
        self.paths = paths or ProjectPaths()

    def load(self, path: str | Path, dataset: str, seed: int, *, smoke: bool = False,
             overrides: Iterable[str] = ()) -> ExperimentConfig:
        raw = self._read(self._locate(path), seen=())
        per_dataset = raw.pop("dataset_overrides", {})
        raw = self._merge(raw, per_dataset.get(dataset, {}))
        if smoke:
            raw = self._merge(raw, self.SMOKE)
        for item in overrides:
            raw = self._merge(raw, self._parse_override(item))
        unknown = sorted(set(raw) - self.TOP_LEVEL)
        if unknown:
            raise ValueError(f"Unknown top-level config keys: {unknown}")
        for key in ("name", "method", "model"):
            if key not in raw:
                raise ValueError(f"{path} does not define {key!r}")
        return ExperimentConfig(
            name=raw["name"], method=raw["method"], label=raw.get("label", ""),
            dataset=dataset, seed=int(seed), max_length=self.dataset(dataset).max_length,
            model=raw["model"],
            training=TrainingConfig.from_mapping(raw.get("training", {})),
            tracking=TrackingConfig.from_mapping(raw.get("tracking", {})),
            storage=StorageConfig.from_mapping(raw.get("storage", {})),
            limit=self.SMOKE_LIMIT if smoke else None,
        )

    def dataset(self, name: str) -> DatasetSpec:
        path = self.paths.configs / "data" / f"{name}.yaml"
        if not path.exists():
            known = sorted(p.stem for p in path.parent.glob("*.yaml"))
            raise ValueError(f"Unknown dataset {name!r}. Choose from {known}")
        return DatasetSpec.from_mapping(yaml.safe_load(path.read_text(encoding="utf-8")))

    def _locate(self, path: str | Path) -> Path:
        for candidate in (Path(path), self.paths.root / path):
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"Config not found: {path}")

    def _read(self, path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
        if path in seen:
            raise ValueError(f"Circular 'extends' at {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        parent = raw.pop("extends", None)
        if parent is None:
            return raw
        return self._merge(self._read((path.parent / parent).resolve(), (*seen, path)), raw)

    @classmethod
    def _merge(cls, base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(base)
        for key, value in update.items():
            current = merged.get(key)
            # A different ``type`` selects another component, so its options start afresh.
            replaces = (isinstance(value, Mapping) and isinstance(current, Mapping)
                        and "type" in value and value["type"] != current.get("type"))
            if isinstance(value, Mapping) and isinstance(current, Mapping) and not replaces:
                merged[key] = cls._merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    @staticmethod
    def _parse_override(item: str) -> dict[str, Any]:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"--set expects key.path=value, got {item!r}")
        parsed = yaml.safe_load(value)
        if isinstance(parsed, str):  # YAML 1.1 reads 1e-5 as text
            try:
                parsed = float(parsed)
            except ValueError:
                pass
        nested: Any = parsed
        for part in reversed(key.split(".")):
            nested = {part: nested}
        return nested
