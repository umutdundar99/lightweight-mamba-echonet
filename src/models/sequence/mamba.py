from __future__ import annotations

import torch
import torch.nn as nn
from mambapy.mamba import Mamba, MambaConfig

from src.models.sequence.base import SequenceModel


class MambaSequence(SequenceModel):
    def __init__(
        self,
        input_dim: int,
        n_layers: int = 2,
        d_state: int = 16,
        expand_factor: int = 2,
        d_conv: int = 4,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ) -> None:
        super().__init__(input_dim, input_dim * (2 if bidirectional else 1))
        self.bidirectional = bidirectional
        config = MambaConfig(
            d_model=input_dim,
            n_layers=n_layers,
            d_state=d_state,
            expand_factor=expand_factor,
            d_conv=d_conv,
            use_cuda=False,
        )
        self.forward_mamba = Mamba(config)
        self.backward_mamba = Mamba(config) if bidirectional else None
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.forward_mamba(x)
        if self.bidirectional:
            reversed_x = torch.flip(x, dims=[1])
            backward = torch.flip(self.backward_mamba(reversed_x), dims=[1])
            outputs = torch.cat([outputs, backward], dim=-1)
        return self.dropout(outputs)
