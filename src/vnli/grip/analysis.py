"""Tests whether the learned gate depends on the individual example."""
from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from vnli.grip.fusion import GatedResidualFusion
from vnli.grip.model import GripModel
from vnli.lib.evaluation import BaseAnalyzer, MetricCalculator
from vnli.lib.evaluation.analysis import AnalysisContext


class GateInterventionAnalyzer(BaseAnalyzer):
    """Test Macro-F1 with original, dev-mean and permuted gates on fixed weights."""

    def __init__(self, permutations: int = 20, seed: int = 42):
        self.permutations, self.seed = permutations, seed

    def analyze(self, context: AnalysisContext) -> dict[str, Any]:
        model = context.model
        if not isinstance(getattr(model.readout, "fusion", None), GatedResidualFusion) \
                or not hasattr(model.readout, "relate"):
            raise ValueError("Gate analysis needs a GRIP readout with a gate")
        _, _, dev_gate = self._collect(model, context, context.dev)
        cls, relation, gate = self._collect(model, context, context.test)
        gold = [item.label for item in context.test]
        generator = torch.Generator().manual_seed(self.seed)
        permuted = [self._score(model, context, cls, relation,
                                gate[self.derangement(len(gold), generator)], gold)
                    for _ in range(self.permutations)]
        fixed = dev_gate.mean(0, keepdim=True).expand_as(gate)
        return {"split": "test", "permutations": self.permutations,
                "original": self._score(model, context, cls, relation, gate, gold),
                "dev_mean": self._score(model, context, cls, relation, fixed, gold),
                "permuted": sum(permuted) / len(permuted), "permuted_scores": permuted}

    @staticmethod
    def derangement(size: int, generator: torch.Generator) -> torch.Tensor:
        """Uniform permutation in which no example keeps its own gate."""
        if size < 2:
            raise ValueError("Permuting gates needs at least two examples")
        identity = torch.arange(size)
        while True:
            order = torch.randperm(size, generator=generator)
            if not order.eq(identity).any():
                return order

    @torch.inference_mode()
    def _collect(self, model: GripModel, context: AnalysisContext, examples):
        model.eval()
        evaluator, parts = context.evaluator, []
        for batch in DataLoader(examples, batch_size=evaluator.batch_size,
                                collate_fn=evaluator.collator):
            batch = {name: tensor.to(evaluator.device) for name, tensor in batch.items()}
            with evaluator.precision.autocast():
                encoded = model.encode(batch)
                cls, relation = encoded[0][:, 0], model.readout.relate(*encoded)
                gate = model.readout.fusion.compute_gate(cls, relation)
            parts.append([item.float().cpu() for item in (cls, relation, gate)])
        return tuple(torch.cat(items) for items in zip(*parts, strict=True))

    @torch.inference_mode()
    def _score(self, model, context, cls, relation, gate, gold) -> float:
        device = context.evaluator.device
        features = model.readout.fusion.combine(cls.to(device), relation.to(device),
                                                gate.to(device))
        predicted = model.head(features).logits.argmax(-1).cpu().tolist()
        return MetricCalculator.compute(gold, predicted)["macro_f1"]
