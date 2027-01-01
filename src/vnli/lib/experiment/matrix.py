"""Grid of configurations, datasets and seeds."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from vnli.lib.config import ConfigLoader, ExperimentConfig


class ExperimentMatrix:
    """Expands a config file or directory. The first seed runs for every cell first."""

    DATASETS = ("vianli", "vimednli", "vinli")
    SEEDS = (42, 2024, 3407)

    def __init__(self, loader: ConfigLoader):
        self.loader = loader

    def files(self, sources: Iterable[str | Path]) -> list[Path]:
        files: list[Path] = []
        for source in sources:
            path = Path(source)
            path = path if path.exists() else self.loader.paths.root / path
            if path.is_dir():
                files.extend(sorted(path.glob("*.yaml")))
            elif path.is_file():
                files.append(path)
            else:
                raise FileNotFoundError(f"Config not found: {source}")
        if not files:
            raise ValueError("The matrix contains no configuration")
        return files

    def expand(self, sources: Iterable[str | Path], datasets: Sequence[str],
               seeds: Sequence[int], *, smoke: bool = False,
               overrides: Sequence[str] = ()) -> list[ExperimentConfig]:
        files = self.files(sources)
        experiments = [self.loader.load(path, dataset, seed, smoke=smoke, overrides=overrides)
                       for seed in seeds for dataset in datasets for path in files]
        ids = [item.run_id for item in experiments]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"Several configs produce the same run id: {duplicates}")
        return experiments
