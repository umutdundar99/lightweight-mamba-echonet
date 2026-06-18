from __future__ import annotations

from typing import Optional

import pandas as pd
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from src.data.echonet_dataset import EchoNetDataset
from src.data.transforms import ClipTransform

_SPLITS = {"train": "TRAIN", "val": "VAL", "test": "TEST"}


class EchoNetDataModule(LightningDataModule):
    def __init__(
        self,
        video_dir: str,
        file_list: str,
        num_frames: int = 32,
        frame_size: int = 112,
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        train_random_start: bool = True,
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.transform = ClipTransform(frame_size)
        self.ef_mean: Optional[float] = None
        self.ef_std: Optional[float] = None
        self.datasets: dict[str, EchoNetDataset] = {}

    def setup(self, stage: Optional[str] = None) -> None:
        frame = pd.read_csv(self.hparams.file_list)
        train_ef = frame[frame["Split"].str.upper() == "TRAIN"]["EF"]
        self.ef_mean = float(train_ef.mean())
        self.ef_std = float(train_ef.std())

        for key, split in _SPLITS.items():
            self.datasets[key] = EchoNetDataset(
                video_dir=self.hparams.video_dir,
                file_list=self.hparams.file_list,
                split=split,
                num_frames=self.hparams.num_frames,
                transform=self.transform,
                random_start=self.hparams.train_random_start and key == "train",
                cache_dir=self.hparams.cache_dir,
            )

    def _dataloader(self, key: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            self.datasets[key],
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers and self.hparams.num_workers > 0,
            drop_last=shuffle,
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._dataloader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._dataloader("test", shuffle=False)
