from __future__ import annotations

import time
from typing import Sequence

import torch
import torch.nn as nn


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    input_shape: Sequence[int],
    device: str = "cpu",
    warmup: int = 5,
    repeats: int = 20,
) -> dict[str, float]:
    model = model.to(device).eval()
    x = torch.randn(*input_shape, device=device)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    for _ in range(warmup):
        model(x)
    if use_cuda:
        torch.cuda.synchronize()

    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        if use_cuda:
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)

    t = torch.tensor(timings)
    mean_s = float(t.mean())
    batch = int(input_shape[0])
    return {
        "latency_ms_mean": mean_s * 1000.0,
        "latency_ms_std": float(t.std()) * 1000.0,
        "throughput_videos_per_s": batch / mean_s if mean_s > 0 else float("nan"),
    }
