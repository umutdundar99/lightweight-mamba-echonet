from __future__ import annotations

import torch
from pytorch_lightning import seed_everything


def set_seed(seed: int, deterministic: bool = False) -> int:
    resolved = seed_everything(seed, workers=True)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    return resolved
