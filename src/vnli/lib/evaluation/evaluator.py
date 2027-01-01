from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from vnli.lib.data.batching import BaseCollator
from vnli.lib.data.records import NLIExample
from vnli.lib.evaluation.metrics import MetricCalculator
from vnli.lib.modeling.base import BaseNLIModel
from vnli.lib.modeling.precision import Precision


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    gold: list[int]
    predicted: list[int]
    probabilities: list[list[float]]
    logits: list[list[float]]


class Evaluator:
    """Deterministic inference over a full split."""

    def __init__(self, collator: BaseCollator, device: torch.device, batch_size: int,
                 precision: str = "fp32"):
        self.collator, self.device, self.batch_size = collator, device, batch_size
        self.precision = Precision(precision, device)

    @torch.inference_mode()
    def run(self, model: BaseNLIModel, examples: Sequence[NLIExample]) -> EvaluationResult:
        model.eval()
        logits = []
        for batch in DataLoader(examples, batch_size=self.batch_size, collate_fn=self.collator,
                                generator=torch.Generator()):
            inputs = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
            with self.precision.autocast():
                logits.append(model(inputs).logits.float().cpu())
        scores = torch.cat(logits)
        if not torch.isfinite(scores).all():
            raise RuntimeError("The model produced non-finite logits")
        gold = [item.label for item in examples]
        predicted = scores.argmax(-1).tolist()
        return EvaluationResult(MetricCalculator.compute(gold, predicted), gold, predicted,
                                scores.softmax(-1).tolist(), scores.tolist())
