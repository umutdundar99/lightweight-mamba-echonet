from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class ClipTransform:
    def __init__(
        self,
        frame_size: int,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        self.frame_size = frame_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    def __call__(self, clip: np.ndarray) -> torch.Tensor:
        if clip.shape[1] != self.frame_size or clip.shape[2] != self.frame_size:
            clip = np.stack(
                [cv2.resize(frame, (self.frame_size, self.frame_size)) for frame in clip]
            )
        tensor = torch.from_numpy(np.ascontiguousarray(clip)).float().div_(255.0)
        tensor = tensor.permute(0, 3, 1, 2).contiguous()
        return (tensor - self.mean) / self.std
