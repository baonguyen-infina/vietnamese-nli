from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vnli.lib.data.records import NLIExample
from vnli.lib.evaluation.evaluator import Evaluator
from vnli.lib.io import AtomicWriter
from vnli.lib.modeling.base import BaseNLIModel


class RepresentationWriter:
    """Saves pair vectors, gates and attention weights as FP16 arrays (``.npz``).

    Rows follow ``<split>_predictions.csv``. Token-level arrays are right-padded with zeros.
    """

    def __init__(self, evaluator: Evaluator):
        self.evaluator = evaluator

    @torch.inference_mode()
    def write(self, path: Path, model: BaseNLIModel, examples: Sequence[NLIExample]) -> bool:
        model.eval()
        parts: dict[str, list[torch.Tensor]] = defaultdict(list)
        for batch in DataLoader(examples, batch_size=self.evaluator.batch_size,
                                collate_fn=self.evaluator.collator,
                                generator=torch.Generator()):
            inputs = {name: tensor.to(self.evaluator.device) for name, tensor in batch.items()
                      if name != "labels"}
            with self.evaluator.precision.autocast():
                for name, values in model.representations(inputs).items():
                    parts[name].append(values.float().cpu())
        if not parts:
            return False
        arrays = {name: self._stack(items) for name, items in parts.items()}

        def _write(target: Path) -> None:
            with target.open("wb") as handle:
                np.savez_compressed(handle, **arrays)

        AtomicWriter.write(path, _write)
        return True

    @staticmethod
    def _stack(items: list[torch.Tensor]) -> np.ndarray:
        width = max(item.shape[-1] for item in items)
        return torch.cat([F.pad(item, (0, width - item.shape[-1]))
                          for item in items]).numpy().astype(np.float16)
