"""Observes the number formats a model really uses, instead of trusting its config."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn

from vnli.lib.config.schema import TrainingConfig
from vnli.lib.modeling.base import BaseNLIModel
from vnli.lib.modeling.precision import Precision


class PrecisionAuditor:
    """Runs one training and one evaluation pass and records every linear layer's output."""

    NAMES = {"bf16": "bfloat16", "fp32": "float32"}

    def __init__(self, config: TrainingConfig, device: torch.device):
        self.config, self.device = config, device

    def run(self, model: BaseNLIModel, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        batch = {name: tensor.to(self.device) for name, tensor in batch.items()}
        report: dict[str, Any] = {
            "parameters": {name: self._parameters(part)
                           for name, part in model.components().items()},
            "train": self._observe(model.train(), batch, self.config.precision, True),
            "eval": self._observe(model.eval(), batch, self.config.eval_precision, False),
            "quantization": self._quantization(model),
        }
        report["problems"] = self._problems(report)
        return report

    @staticmethod
    def _parameters(module: nn.Module) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for parameter in module.parameters():
            kind = "trainable" if parameter.requires_grad else "frozen"
            packed = type(parameter).__name__ == "Params4bit"
            dtype = "4bit" if packed else str(parameter.dtype).removeprefix("torch.")
            counts[f"{kind} {dtype}"] += 1
        return dict(counts)

    def _observe(self, model, batch, mode: str, backward: bool) -> dict[str, dict[str, int]]:
        seen: dict[str, Counter[str]] = defaultdict(Counter)
        handles = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                part = name.partition(".")[0]
                handles.append(module.register_forward_hook(
                    lambda _module, _inputs, output, part=part: seen[part].update(
                        [str(output.dtype).removeprefix("torch.")])))
        try:
            with nullcontext() if backward else torch.inference_mode():
                with Precision(mode, self.device).autocast():
                    loss = model(batch).loss
                if backward:
                    loss.backward()
                    model.zero_grad(set_to_none=True)
        finally:
            for handle in handles:
                handle.remove()
        return {part: dict(counts) for part, counts in seen.items()}

    @staticmethod
    def _quantization(model: nn.Module) -> dict[str, Any]:
        # PEFT wraps each layer in a class that is also called Linear4bit.
        layers = [m for m in model.modules() if type(m).__name__ == "Linear4bit"
                  and type(m).__module__.startswith("bitsandbytes")]
        if not layers:
            return {}
        return {"layers": len(layers),
                "type": sorted({m.weight.quant_type for m in layers}),
                "double": sorted({bool(m.weight.compress_statistics) for m in layers}),
                "compute": sorted({str(m.compute_dtype).removeprefix("torch.")
                                   for m in layers})}

    def _problems(self, report: dict[str, Any]) -> list[str]:
        problems = []
        for part, counts in report["parameters"].items():
            wrong = [kind for kind in counts
                     if kind.startswith("trainable") and kind != "trainable float32"]
            if wrong:
                problems.append(f"{part}: trainable weights are not FP32: {wrong}")
        if self.device.type == "cuda":
            for phase, mode in (("train", self.config.precision),
                                ("eval", self.config.eval_precision)):
                for part, counts in report[phase].items():
                    # The frozen decoder stays in its BF16 compute type in both phases.
                    if part != "decoder" and set(counts) != {self.NAMES[mode]}:
                        problems.append(f"{part} ran {phase} in {counts}, expected {mode}")
        quantization = report["quantization"]
        if quantization and (quantization["type"], quantization["double"],
                             quantization["compute"]) != (["nf4"], [True], ["bfloat16"]):
            problems.append(f"unexpected quantization: {quantization}")
        return problems
