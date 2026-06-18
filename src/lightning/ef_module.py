from __future__ import annotations

import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningModule
from torchmetrics import MetricCollection

from src.losses.regression import build_loss
from src.metrics.regression_metrics import build_metrics
from src.models.build import build_model


class EFRegressionModule(LightningModule):
    def __init__(
        self,
        model_cfg: DictConfig,
        optimizer_cfg: DictConfig,
        ef_mean: float,
        ef_std: float,
        loss: str = "mse",
    ) -> None:
        super().__init__()
        model_cfg = OmegaConf.to_container(OmegaConf.create(model_cfg), resolve=True)
        optimizer_cfg = OmegaConf.to_container(OmegaConf.create(optimizer_cfg), resolve=True)
        self.save_hyperparameters()
        self.model = build_model(OmegaConf.create(model_cfg))
        self.loss_fn = build_loss(loss)
        self.register_buffer("ef_mean", torch.tensor(float(ef_mean)))
        self.register_buffer("ef_std", torch.tensor(float(ef_std)))
        self.train_metrics = build_metrics("train_")
        self.val_metrics = build_metrics("val_")
        self.test_metrics = build_metrics("test_")

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.model(frames)

    def _standardize(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.ef_mean) / self.ef_std

    def _destandardize(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.ef_std + self.ef_mean

    def _step(self, batch: dict, metrics: MetricCollection, stage: str) -> torch.Tensor:
        frames, ef = batch["frames"], batch["ef"]
        pred_std = self.model(frames)
        loss = self.loss_fn(pred_std, self._standardize(ef))
        metrics.update(self._destandardize(pred_std.detach().float()), ef)
        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=ef.size(0))
        return loss

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, self.train_metrics, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        self._step(batch, self.val_metrics, "val")

    def test_step(self, batch: dict, batch_idx: int) -> None:
        self._step(batch, self.test_metrics, "test")

    def on_train_epoch_end(self) -> None:
        self.log_dict(self.train_metrics.compute(), prog_bar=True)
        self.train_metrics.reset()

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute(), prog_bar=True)
        self.val_metrics.reset()

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metrics.compute())
        self.test_metrics.reset()

    def configure_optimizers(self):
        cfg = OmegaConf.create(self.hparams.optimizer_cfg)
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = cfg.get("scheduler", None)
        if scheduler == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}
        if scheduler == "plateau":
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": sched, "monitor": "val_loss"}}
        return optimizer
