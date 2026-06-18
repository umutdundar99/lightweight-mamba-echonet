from __future__ import annotations

import torch
from torchmetrics import (
    MeanAbsoluteError,
    MeanSquaredError,
    MetricCollection,
    PearsonCorrCoef,
    R2Score,
)
from torchmetrics.functional import (
    mean_absolute_error,
    mean_squared_error,
    pearson_corrcoef,
    r2_score,
)


def build_metrics(prefix: str = "") -> MetricCollection:
    return MetricCollection(
        {
            "mae": MeanAbsoluteError(),
            "rmse": MeanSquaredError(squared=False),
            "pearson": PearsonCorrCoef(),
            "r2": R2Score(),
        },
        prefix=prefix,
    )


def compute_regression_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    preds = preds.float()
    targets = targets.float()
    return {
        "mae": float(mean_absolute_error(preds, targets)),
        "rmse": float(mean_squared_error(preds, targets, squared=False)),
        "pearson": float(pearson_corrcoef(preds, targets)),
        "r2": float(r2_score(preds, targets)),
    }
