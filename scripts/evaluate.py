from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.analysis.error_analysis import build_predictions_frame
from src.lightning.ef_module import EFRegressionModule
from src.metrics.regression_metrics import compute_regression_metrics
from src.utils.latency import measure_latency
from src.utils.params import parameter_summary
from src.utils.seed import set_seed

_LOADERS = {
    "train": "train_dataloader",
    "val": "val_dataloader",
    "test": "test_dataloader",
}


@torch.no_grad()
def _collect_predictions(module: EFRegressionModule, loader, device: str, limit_batches=None):
    preds, labels, filenames = [], [], []
    for i, batch in enumerate(loader):
        if limit_batches is not None and i >= limit_batches:
            break
        pred_std = module(batch["frames"].to(device))
        preds.append(module._destandardize(pred_std).float().cpu())
        labels.append(batch["ef"].float())
        filenames.extend(batch["filename"])
    return torch.cat(preds), torch.cat(labels), filenames


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed, cfg.deterministic)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    module = EFRegressionModule.load_from_checkpoint(cfg.eval.ckpt_path, map_location=device)
    module.eval().to(device)
    model_name = OmegaConf.create(module.hparams.model_cfg).name

    datamodule = instantiate(cfg.data)
    datamodule.setup()
    loader = getattr(datamodule, _LOADERS[cfg.eval.split])()

    preds, labels, filenames = _collect_predictions(module, loader, device, cfg.eval.limit_batches)
    metrics = compute_regression_metrics(preds, labels)
    params = parameter_summary(module.model)
    latency = measure_latency(
        module.model,
        input_shape=(1, cfg.data.num_frames, 3, cfg.data.frame_size, cfg.data.frame_size),
        device=device,
        repeats=cfg.eval.latency_repeats,
    )

    output_dir = Path(cfg.eval.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}_{cfg.eval.split}"

    frame = build_predictions_frame(model_name, cfg.eval.split, filenames, labels.tolist(), preds.tolist())
    frame.to_csv(output_dir / f"predictions_{stem}.csv", index=False)

    report = {
        "model": model_name,
        "split": cfg.eval.split,
        "num_samples": int(len(filenames)),
        **metrics,
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        **latency,
    }
    (output_dir / f"metrics_{stem}.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
