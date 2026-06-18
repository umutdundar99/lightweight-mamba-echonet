from __future__ import annotations

import torch.nn as nn


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    params = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def parameter_summary(module: nn.Module) -> dict[str, int]:
    total = count_parameters(module)
    trainable = count_parameters(module, trainable_only=True)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def format_count(n: float) -> str:
    for unit in ("", "K", "M", "B"):
        if abs(n) < 1000.0:
            return f"{int(n)}" if unit == "" else f"{n:.2f}{unit}"
        n /= 1000.0
    return f"{n:.2f}T"
