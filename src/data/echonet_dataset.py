from __future__ import annotations

import os
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def read_video(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)


def sample_frame_indices(num_frames: int, target: int, random_start: bool) -> np.ndarray:
    if num_frames <= target:
        indices = np.arange(num_frames)
        if num_frames < target:
            pad = np.full(target - num_frames, num_frames - 1, dtype=np.int64)
            indices = np.concatenate([indices, pad])
        return indices

    bins = np.linspace(0, num_frames, target + 1)
    lows, highs = bins[:-1], bins[1:]
    frac = torch.rand(target).numpy() if random_start else np.full(target, 0.5)
    indices = (lows + frac * (highs - lows)).astype(np.int64)
    return np.clip(indices, 0, num_frames - 1)


class EchoNetDataset(Dataset):
    def __init__(
        self,
        video_dir: str,
        file_list: str,
        split: str,
        num_frames: int,
        transform: Callable[[np.ndarray], torch.Tensor],
        random_start: bool = False,
        cache_dir: Optional[str] = None,
    ) -> None:
        frame = pd.read_csv(file_list)
        frame = frame[frame["Split"].str.upper() == split.upper()].reset_index(drop=True)
        self.records = frame[["FileName", "EF"]].to_dict("records")
        self.video_dir = video_dir
        self.num_frames = num_frames
        self.transform = transform
        self.random_start = random_start
        self.cache_dir = cache_dir
        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)

    def __len__(self) -> int:
        return len(self.records)

    def _load_video(self, filename: str) -> np.ndarray:
        if self.cache_dir is not None:
            cache_path = os.path.join(self.cache_dir, f"{filename}.npy")
            if os.path.exists(cache_path):
                return np.load(cache_path)
            video = read_video(os.path.join(self.video_dir, f"{filename}.avi"))
            np.save(cache_path, video)
            return video
        return read_video(os.path.join(self.video_dir, f"{filename}.avi"))

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        filename = str(record["FileName"])
        video = self._load_video(filename)
        indices = sample_frame_indices(len(video), self.num_frames, self.random_start)
        clip = self.transform(video[indices])
        ef = torch.tensor(float(record["EF"]), dtype=torch.float32)
        return {"frames": clip, "ef": ef, "filename": filename}
