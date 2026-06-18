from __future__ import annotations

import torch
import torch.nn as nn

from src.models.sequence.base import SequenceModel
from src.models.sequence.mamba import MambaSequence


class MotionGatedMambaSequence(SequenceModel):
    def __init__(
        self,
        input_dim: int,
        n_layers: int = 2,
        d_state: int = 16,
        expand_factor: int = 2,
        d_conv: int = 4,
        dropout: float = 0.0,
        bidirectional: bool = False,
        use_second_order: bool = False,
    ) -> None:
        super().__init__(input_dim, input_dim * (2 if bidirectional else 1))
        self.use_second_order = use_second_order
        motion_dim = input_dim * (2 if use_second_order else 1)
        self.norm = nn.LayerNorm(motion_dim)
        self.motion_proj = nn.Linear(motion_dim, input_dim)
        self.activation = nn.SiLU()
        self.gate = nn.Linear(input_dim, input_dim)
        self.mamba = MambaSequence(
            input_dim,
            n_layers=n_layers,
            d_state=d_state,
            expand_factor=expand_factor,
            d_conv=d_conv,
            dropout=dropout,
            bidirectional=bidirectional,
        )

    def _motion_features(self, x: torch.Tensor) -> torch.Tensor:
        velocity = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        if not self.use_second_order:
            return velocity
        acceleration = torch.cat(
            [torch.zeros_like(x[:, :2]), x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]], dim=1
        )
        return torch.cat([velocity, acceleration], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        motion = self.activation(self.motion_proj(self.norm(self._motion_features(x))))
        gate = torch.sigmoid(self.gate(motion))
        return self.mamba(x * (1.0 + gate))
