from __future__ import annotations

import torch


class GPUMonitor:
    """Device name, peak memory and timing synchronization."""

    def __init__(self, device: torch.device):
        self.device = device
        self.is_cuda = device.type == "cuda"

    @property
    def name(self) -> str:
        return torch.cuda.get_device_name(self.device) if self.is_cuda else "cpu"

    def reset(self) -> None:
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_gib(self) -> float:
        return torch.cuda.max_memory_allocated(self.device) / 2**30 if self.is_cuda else 0.0

    def synchronize(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
