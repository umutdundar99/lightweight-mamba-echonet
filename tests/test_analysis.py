from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from src.analysis.error_analysis import (
    absolute_error_by_bucket,
    build_predictions_frame,
    ef_bucket,
    residual_correlation,
    worst_cases,
)
from src.metrics.regression_metrics import compute_regression_metrics

ROOT = Path(__file__).resolve().parents[1]


def _load_sweep():
    spec = importlib.util.spec_from_file_location("sweep", ROOT / "scripts" / "sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ef_bucket_assignment():
    buckets = ef_bucket([30.0, 45.0, 60.0])
    assert list(buckets) == ["low", "mid", "high"]


def test_compute_regression_metrics():
    preds = torch.tensor([10.0, 20.0, 30.0, 40.0])
    targets = torch.tensor([12.0, 18.0, 33.0, 39.0])
    metrics = compute_regression_metrics(preds, targets)
    assert abs(metrics["mae"] - 2.0) < 1e-6
    assert metrics["pearson"] > 0.95
    assert set(metrics) == {"mae", "rmse", "pearson", "r2"}


def test_predictions_frame_and_aggregations():
    frames = []
    for model in ("mamba", "lstm"):
        frames.append(
            build_predictions_frame(
                model,
                "test",
                [f"v{i}" for i in range(5)],
                y_true=[20.0, 35.0, 45.0, 55.0, 70.0],
                y_pred=[25.0, 30.0, 50.0, 52.0, 65.0],
            )
        )
    import pandas as pd

    frame = pd.concat(frames, ignore_index=True)
    assert {"model", "filename", "y_true", "y_pred", "residual", "abs_error", "ef_bucket"} <= set(frame.columns)

    buckets = absolute_error_by_bucket(frame)
    assert {"model", "ef_bucket", "mean", "median", "count"} <= set(buckets.columns)

    worst = worst_cases(frame, n=2)
    assert len(worst) == 4

    corr = residual_correlation(frame)
    assert corr.shape == (2, 2)


def test_sweep_command_generation():
    sweep = _load_sweep()
    grid_cmds = sweep.build_commands(
        {"base_overrides": ["trainer=default"], "grid": {"model": ["lstm", "mamba"], "seed": [1, 2]}}
    )
    assert len(grid_cmds) == 1
    assert "-m" in grid_cmds[0]
    assert "model=lstm,mamba" in grid_cmds[0]
    assert "seed=1,2" in grid_cmds[0]

    run_cmds = sweep.build_commands(
        {"runs": [{"model": "lstm", "model.sequence.hidden_dim": 452}]}
    )
    assert len(run_cmds) == 1
    assert "model=lstm" in run_cmds[0]
    assert "model.sequence.hidden_dim=452" in run_cmds[0]
