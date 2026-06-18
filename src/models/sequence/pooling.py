from __future__ import annotations

import torch
import torch.nn as nn

POOLING_MODES = ("mean", "last", "max")


class TemporalPooling(nn.Module):
    def __init__(self, mode: str = "mean") -> None:
        super().__init__()
        if mode not in POOLING_MODES:
            raise ValueError(f"unknown pooling mode '{mode}', expected one of {POOLING_MODES}")
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "mean":
            return x.mean(dim=1)
        if self.mode == "last":
            return x[:, -1]
        return x.amax(dim=1)
