from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from vnli.lib.data.labels import LabelSchema
from vnli.lib.data.records import NLIExample
from vnli.lib.evaluation.evaluator import EvaluationResult
from vnli.lib.io import AtomicWriter


class PredictionWriter:
    """``<split>_predictions.csv`` has ids and scores; ``<split>_samples.csv`` adds the text."""

    @staticmethod
    def write(run_dir: Path, split: str, examples: Sequence[NLIExample],
              result: EvaluationResult) -> None:
        rows, samples = [], []
        for item, predicted, scores, logits in zip(
                examples, result.predicted, result.probabilities, result.logits, strict=True):
            rows.append({"id": item.id,
                         "gold": LabelSchema.decode(item.label),
                         "predicted": LabelSchema.decode(predicted),
                         "correct": int(item.label == predicted),
                         **{f"p_{name}": f"{score:.6f}"
                            for name, score in zip(LabelSchema.NAMES, scores, strict=True)},
                         **{f"logit_{name}": f"{value:.6f}"
                            for name, value in zip(LabelSchema.NAMES, logits, strict=True)}})
            samples.append({**rows[-1], "premise": item.premise,
                            "hypothesis": item.hypothesis})
        AtomicWriter.csv(Path(run_dir) / f"{split}_predictions.csv", rows)
        AtomicWriter.csv(Path(run_dir) / f"{split}_samples.csv", samples)

    @staticmethod
    def read(path: Path) -> list[dict[str, str]]:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
