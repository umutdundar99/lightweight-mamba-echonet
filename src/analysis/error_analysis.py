from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

EF_BUCKET_EDGES: tuple[float, float] = (40.0, 50.0)
EF_BUCKET_LABELS: tuple[str, str, str] = ("low", "mid", "high")


def ef_bucket(values: Sequence[float], edges: tuple[float, float] = EF_BUCKET_EDGES) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    labels = np.full(values.shape, EF_BUCKET_LABELS[2], dtype=object)
    labels[values < edges[1]] = EF_BUCKET_LABELS[1]
    labels[values < edges[0]] = EF_BUCKET_LABELS[0]
    return labels


def build_predictions_frame(
    model: str,
    split: str,
    filenames: Sequence[str],
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "model": model,
            "split": split,
            "filename": list(filenames),
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
        }
    )
    frame["residual"] = frame["y_pred"] - frame["y_true"]
    frame["abs_error"] = frame["residual"].abs()
    frame["ef_bucket"] = ef_bucket(frame["y_true"].to_numpy())
    return frame


def absolute_error_by_bucket(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["model", "ef_bucket"])["abs_error"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )
    grouped["ef_bucket"] = pd.Categorical(
        grouped["ef_bucket"], categories=list(EF_BUCKET_LABELS), ordered=True
    )
    return grouped.sort_values(["model", "ef_bucket"]).reset_index(drop=True)


def worst_cases(frame: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return (
        frame.sort_values("abs_error", ascending=False)
        .groupby("model", group_keys=False)
        .head(n)
        .reset_index(drop=True)
    )


def residual_correlation(frame: pd.DataFrame) -> pd.DataFrame:
    pivot = frame.pivot_table(index="filename", columns="model", values="residual")
    return pivot.corr()
