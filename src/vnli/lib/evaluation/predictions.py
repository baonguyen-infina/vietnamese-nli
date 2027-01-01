from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from vnli.lib.data.labels import LabelSchema
from vnli.lib.data.records import NLIExample
from vnli.lib.evaluation.evaluator import EvaluationResult
from vnli.lib.io import AtomicWriter


class PredictionWriter:
    """Per-example predictions with label names, so files are readable on their own."""

    @staticmethod
    def write(path: Path, examples: Sequence[NLIExample], result: EvaluationResult) -> Path:
        rows = []
        for item, predicted, scores in zip(examples, result.predicted, result.probabilities,
                                           strict=True):
            rows.append({"id": item.id, "premise": item.premise, "hypothesis": item.hypothesis,
                         "gold": LabelSchema.decode(item.label),
                         "predicted": LabelSchema.decode(predicted),
                         **{f"p_{name}": f"{score:.6f}"
                            for name, score in zip(LabelSchema.NAMES, scores, strict=True)}})
        return AtomicWriter.csv(path, rows)

    @staticmethod
    def read(path: Path) -> list[dict[str, str]]:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
