from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.datamodule import EchoNetDataModule
from src.data.echonet_dataset import EchoNetDataset, sample_frame_indices
from src.data.transforms import ClipTransform

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "Videos"
FILE_LIST = ROOT / "dataset" / "FileList.csv"

pytestmark = pytest.mark.skipif(
    not FILE_LIST.exists() or not VIDEO_DIR.exists(),
    reason="EchoNet-Dynamic files not found",
)

NUM_FRAMES = 32
FRAME_SIZE = 112


def test_sample_frame_indices_shapes():
    assert sample_frame_indices(100, NUM_FRAMES, random_start=False).shape == (NUM_FRAMES,)
    assert sample_frame_indices(100, NUM_FRAMES, random_start=True).shape == (NUM_FRAMES,)
    short = sample_frame_indices(10, NUM_FRAMES, random_start=False)
    assert short.shape == (NUM_FRAMES,)
    assert short.max() <= 9


def test_dataset_item_shapes():
    dataset = EchoNetDataset(
        video_dir=str(VIDEO_DIR),
        file_list=str(FILE_LIST),
        split="VAL",
        num_frames=NUM_FRAMES,
        transform=ClipTransform(FRAME_SIZE),
    )
    assert len(dataset) > 0
    sample = dataset[0]
    assert sample["frames"].shape == (NUM_FRAMES, 3, FRAME_SIZE, FRAME_SIZE)
    assert sample["frames"].dtype == torch.float32
    assert torch.isfinite(sample["frames"]).all()
    assert sample["ef"].ndim == 0
    assert 0.0 <= float(sample["ef"]) <= 100.0
    assert isinstance(sample["filename"], str)


def test_datamodule_setup_and_batch():
    dm = EchoNetDataModule(
        video_dir=str(VIDEO_DIR),
        file_list=str(FILE_LIST),
        num_frames=NUM_FRAMES,
        frame_size=FRAME_SIZE,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )
    dm.setup()
    assert dm.ef_mean is not None and dm.ef_std is not None and dm.ef_std > 0
    assert all(len(dm.datasets[k]) > 0 for k in ("train", "val", "test"))

    batch = next(iter(dm.val_dataloader()))
    assert batch["frames"].shape == (2, NUM_FRAMES, 3, FRAME_SIZE, FRAME_SIZE)
    assert batch["ef"].shape == (2,)
    assert len(batch["filename"]) == 2
