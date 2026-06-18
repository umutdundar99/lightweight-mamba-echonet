from __future__ import annotations

import torch.nn as nn

_LOSSES = {"mse": nn.MSELoss, "l1": nn.L1Loss, "huber": nn.HuberLoss}


def build_loss(name: str = "mse") -> nn.Module:
    if name not in _LOSSES:
        raise ValueError(f"unknown loss '{name}', expected one of {tuple(_LOSSES)}")
    return _LOSSES[name]()
