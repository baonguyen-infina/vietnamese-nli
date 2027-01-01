from __future__ import annotations

from torch import nn

from vnli.lib.modeling.base import BaseNLIModel


class ParameterCounter:
    """Counts logical parameters; packed 4-bit tensors store two weights per element."""

    @staticmethod
    def count(module: nn.Module, trainable_only: bool = False) -> int:
        total = 0
        for parameter in module.parameters():
            if trainable_only and not parameter.requires_grad:
                continue
            packed = (type(parameter).__name__ == "Params4bit"
                      and not parameter.is_floating_point())
            total += parameter.numel() * (2 if packed else 1)
        return total

    @classmethod
    def report(cls, model: BaseNLIModel) -> dict[str, int]:
        report = {"total": cls.count(model), "trainable": cls.count(model, True)}
        report.update({name: cls.count(part) for name, part in model.components().items()})
        return report
