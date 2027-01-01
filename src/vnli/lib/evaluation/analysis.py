"""Analyses that run on a finished experiment."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vnli.lib.data.labels import LabelSchema
from vnli.lib.data.records import NLIExample
from vnli.lib.evaluation.evaluator import Evaluator
from vnli.lib.evaluation.metrics import MetricCalculator
from vnli.lib.modeling.base import BaseNLIModel


@dataclass
class AnalysisContext:
    """A trained model with the splits it may be analysed on."""

    model: BaseNLIModel
    evaluator: Evaluator
    dev: Sequence[NLIExample]
    test: Sequence[NLIExample]


class BaseAnalyzer(ABC):
    @abstractmethod
    def analyze(self, context: AnalysisContext) -> dict[str, Any]:
        """Return a JSON-serializable report."""


class ErrorAnalyzer(BaseAnalyzer):
    """Dev confusion matrix, ranked confusions and example errors."""

    def __init__(self, examples_per_confusion: int = 5):
        self.examples_per_confusion = examples_per_confusion

    def analyze(self, context: AnalysisContext) -> dict[str, Any]:
        result = context.evaluator.run(context.model, context.dev)
        errors = [(item, predicted)
                  for item, predicted in zip(context.dev, result.predicted, strict=True)
                  if item.label != predicted]
        counts = Counter((item.label, predicted) for item, predicted in errors)
        confusions = []
        for (gold, predicted), count in counts.most_common():
            samples = [item for item, guess in errors
                       if (item.label, guess) == (gold, predicted)]
            confusions.append({
                "gold": LabelSchema.decode(gold), "predicted": LabelSchema.decode(predicted),
                "count": count,
                "examples": [{"id": s.id, "premise": s.premise, "hypothesis": s.hypothesis}
                             for s in samples[:self.examples_per_confusion]]})
        return {"split": "dev", "labels": list(LabelSchema.NAMES), "metrics": result.metrics,
                "confusion_matrix": MetricCalculator.confusion(result.gold, result.predicted),
                "total_errors": len(errors), "confusions": confusions}
