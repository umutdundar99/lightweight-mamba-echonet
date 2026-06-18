from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from src.lightning.ef_module import EFRegressionModule
from src.utils.params import format_count, parameter_summary
from src.utils.seed import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed, cfg.deterministic)

    datamodule = instantiate(cfg.data)
    datamodule.setup()

    module = EFRegressionModule(
        model_cfg=cfg.model,
        optimizer_cfg=cfg.optimizer,
        ef_mean=datamodule.ef_mean,
        ef_std=datamodule.ef_std,
        loss=cfg.loss,
    )

    summary = parameter_summary(module.model)
    print(
        f"[params] {cfg.model.name}: total={format_count(summary['total'])} "
        f"trainable={format_count(summary['trainable'])}"
    )

    logger = instantiate(cfg.logger)
    callbacks = [
        ModelCheckpoint(monitor="val_mae", mode="min", save_top_k=1, filename="best", save_last=True),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    trainer = pl.Trainer(logger=logger, callbacks=callbacks, **trainer_kwargs)
    trainer.fit(module, datamodule=datamodule)


if __name__ == "__main__":
    main()
