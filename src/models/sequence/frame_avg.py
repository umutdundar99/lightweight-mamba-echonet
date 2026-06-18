from __future__ import annotations

import torch

from src.models.sequence.base import SequenceModel


class FrameAverage(SequenceModel):
    def __init__(self, input_dim: int) -> None:
        super().__init__(input_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
