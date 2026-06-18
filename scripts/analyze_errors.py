from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.analysis.error_analysis import (
    EF_BUCKET_LABELS,
    absolute_error_by_bucket,
    residual_correlation,
    worst_cases,
)
from src.metrics.regression_metrics import compute_regression_metrics


def load_predictions(inputs: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in inputs]
    if not frames:
        raise FileNotFoundError("no prediction CSV files found")
    return pd.concat(frames, ignore_index=True)


def metrics_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in frame.groupby("model"):
        metrics = compute_regression_metrics(
            torch.tensor(group["y_pred"].to_numpy()), torch.tensor(group["y_true"].to_numpy())
        )
        rows.append({"model": model, **metrics, "num_samples": len(group)})
    return pd.DataFrame(rows)


def plot_scatter(frame: pd.DataFrame, out_path: Path) -> None:
    models = sorted(frame["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4), squeeze=False)
    lo, hi = frame["y_true"].min(), frame["y_true"].max()
    for ax, model in zip(axes[0], models):
        group = frame[frame["model"] == model]
        ax.scatter(group["y_true"], group["y_pred"], s=8, alpha=0.4)
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
        ax.set_title(model)
        ax.set_xlabel("true EF")
        ax.set_ylabel("predicted EF")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_residual_hist(frame: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, group in frame.groupby("model"):
        ax.hist(group["residual"], bins=40, histtype="step", label=model)
    ax.axvline(0.0, color="k", linewidth=1)
    ax.set_xlabel("residual (pred - true)")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_by_bucket(bucket_frame: pd.DataFrame, out_path: Path) -> None:
    models = sorted(bucket_frame["model"].unique())
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(EF_BUCKET_LABELS))
    for i, model in enumerate(models):
        group = bucket_frame[bucket_frame["model"] == model].set_index("ef_bucket")
        values = [float(group.loc[b, "mean"]) if b in group.index else 0.0 for b in EF_BUCKET_LABELS]
        ax.bar(x + i * width, values, width=width, label=model)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(list(EF_BUCKET_LABELS))
    ax.set_xlabel("EF range")
    ax.set_ylabel("mean absolute error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare EF prediction errors across models")
    parser.add_argument("--predictions-dir", type=Path, default=Path("eval_results"))
    parser.add_argument("--inputs", type=Path, nargs="*", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis"))
    parser.add_argument("--worst-n", type=int, default=20)
    args = parser.parse_args()

    inputs = args.inputs or sorted(args.predictions_dir.glob("predictions_*.csv"))
    frame = load_predictions(list(inputs))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics_table(frame).to_csv(args.output_dir / "metrics_comparison.csv", index=False)
    bucket_frame = absolute_error_by_bucket(frame)
    bucket_frame.to_csv(args.output_dir / "abs_error_by_ef_range.csv", index=False)
    worst_cases(frame, args.worst_n).to_csv(args.output_dir / "worst_cases.csv", index=False)
    residual_correlation(frame).to_csv(args.output_dir / "residual_correlation.csv")

    plot_scatter(frame, args.output_dir / "scatter_pred_vs_true.png")
    plot_residual_hist(frame, args.output_dir / "residual_distribution.png")
    plot_error_by_bucket(bucket_frame, args.output_dir / "abs_error_by_ef_range.png")

    print(f"wrote analysis outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
