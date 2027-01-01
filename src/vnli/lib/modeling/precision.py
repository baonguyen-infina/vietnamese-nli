from __future__ import annotations

import torch


class Precision:
    """Autocast policy. BF16 applies on CUDA only; CPU runs stay in FP32."""

    def __init__(self, mode: str, device: torch.device):
        self.device = device
        self.enabled = mode == "bf16" and device.type == "cuda"
        if self.enabled and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support BF16. Choose L4, A100, H100 or H200.")

    def autocast(self) -> torch.autocast:
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.enabled)
