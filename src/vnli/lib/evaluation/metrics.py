from __future__ import annotations

from collections.abc import Sequence

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from vnli.lib.data.labels import LabelSchema


class MetricCalculator:
    """Accuracy, Macro-F1 and per-class scores in [0, 1]."""

    @staticmethod
    def compute(gold: Sequence[int], predicted: Sequence[int]) -> dict[str, float]:
        if len(gold) != len(predicted) or not len(gold):
            raise ValueError("Metrics need equally long, non-empty label sequences")
        precision, recall, f1, _ = precision_recall_fscore_support(
            gold, predicted, labels=LabelSchema.IDS, average=None, zero_division=0)
        metrics = {"accuracy": float(accuracy_score(gold, predicted)),
                   "macro_f1": float(f1.mean())}
        for index, name in enumerate(LabelSchema.NAMES):
            metrics[f"precision_{name}"] = float(precision[index])
            metrics[f"recall_{name}"] = float(recall[index])
            metrics[f"f1_{name}"] = float(f1[index])
        return metrics

    @staticmethod
    def confusion(gold: Sequence[int], predicted: Sequence[int]) -> list[list[int]]:
        """Rows are gold labels and columns are predictions, in ``LabelSchema`` order."""
        return confusion_matrix(gold, predicted, labels=LabelSchema.IDS).tolist()
