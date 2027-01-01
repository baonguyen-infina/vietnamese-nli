from __future__ import annotations

import statistics
import time
from collections.abc import Sequence

import torch

from vnli.lib.data.batching import BaseCollator
from vnli.lib.data.records import NLIExample
from vnli.lib.modeling.base import BaseNLIModel
from vnli.lib.modeling.precision import Precision
from vnli.lib.profiling.gpu import GPUMonitor


class LatencyBenchmark:
    """Milliseconds per example for transfer, forward pass and prediction retrieval.

    Tokenization happens before the clock starts. Warmup batches are discarded and the
    full pass is repeated; the median is the headline number.
    """

    def __init__(self, collator: BaseCollator, device: torch.device, batch_size: int,
                 precision: str = "fp32", warmup_batches: int = 5, repeats: int = 3):
        self.collator, self.device, self.batch_size = collator, device, batch_size
        self.precision = Precision(precision, device)
        self.monitor = GPUMonitor(device)
        self.warmup_batches, self.repeats = warmup_batches, repeats

    @torch.inference_mode()
    def run(self, model: BaseNLIModel, examples: Sequence[NLIExample]) -> dict:
        model.eval()
        batches = []
        for start in range(0, len(examples), self.batch_size):
            batch = self.collator(examples[start:start + self.batch_size])
            batch.pop("labels")
            batches.append(batch)
        for index in range(self.warmup_batches):
            self._predict(model, batches[index % len(batches)])
        self.monitor.reset()
        timings = []
        for _ in range(self.repeats):
            self.monitor.synchronize()
            started = time.perf_counter()
            for batch in batches:
                self._predict(model, batch)
            self.monitor.synchronize()
            timings.append((time.perf_counter() - started) * 1000 / len(examples))
        return {"ms_per_example": statistics.median(timings), "repeats_ms": timings,
                "batch_size": self.batch_size, "examples": len(examples),
                "device": self.monitor.name, "peak_memory_gib": self.monitor.peak_gib()}

    def _predict(self, model: BaseNLIModel, batch: dict[str, torch.Tensor]) -> list[int]:
        inputs = {name: tensor.to(self.device) for name, tensor in batch.items()}
        with self.precision.autocast():
            return model(inputs).logits.argmax(-1).cpu().tolist()
