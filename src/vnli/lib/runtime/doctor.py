from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass

import torch

from vnli.lib.paths import ProjectPaths


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    required: bool = True


class EnvironmentDoctor:
    """Finds missing prerequisites before an expensive run starts."""

    MIN_FREE_GIB = 40

    def __init__(self, paths: ProjectPaths):
        self.paths = paths

    def run(self) -> list[Check]:
        cuda = torch.cuda.is_available()
        checks = [Check("CUDA GPU", cuda, torch.cuda.get_device_name() if cuda else "not found")]
        if cuda:
            free, total = torch.cuda.mem_get_info()
            checks.append(Check("BF16", torch.cuda.is_bf16_supported(), "mixed precision"))
            checks.append(Check("GPU memory", free / total > 0.8,
                                f"{free / 2**30:.0f}/{total / 2**30:.0f} GiB free"))
        self.paths.outputs.mkdir(parents=True, exist_ok=True)
        free_disk = shutil.disk_usage(self.paths.outputs).free / 2**30
        checks.append(Check("Disk", free_disk > self.MIN_FREE_GIB, f"{free_disk:.0f} GiB free"))
        checks.append(self._package("bitsandbytes", "4-bit SAHLM decoders", required=True))
        checks.append(self._package("wandb", "experiment tracking", required=False))
        for name, purpose in (("HF_TOKEN", "gated models and uploads"),
                              ("WANDB_API_KEY", "experiment tracking")):
            checks.append(Check(name, bool(os.environ.get(name)), purpose, required=False))
        return checks

    @staticmethod
    def _package(name: str, purpose: str, required: bool) -> Check:
        return Check(name, importlib.util.find_spec(name) is not None, purpose, required)
