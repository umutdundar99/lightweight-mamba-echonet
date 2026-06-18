from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

_FINETUNE_MODES = ("full", "freeze", "last_block")


class ResNetEncoder(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        finetune: str = "full",
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        if finetune not in _FINETUNE_MODES:
            raise ValueError(f"unknown finetune mode '{finetune}', expected one of {_FINETUNE_MODES}")
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embed_dim = embed_dim
        self.proj = nn.Identity() if embed_dim == self.feature_dim else nn.Linear(self.feature_dim, embed_dim)
        self._apply_finetune(finetune)

    def _apply_finetune(self, mode: str) -> None:
        if mode == "full":
            return
        for param in self.backbone.parameters():
            param.requires_grad = False
        if mode == "last_block":
            for param in self.backbone.layer4.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        feats = self.proj(self.backbone(x.reshape(b * t, c, h, w)))
        return feats.reshape(b, t, self.embed_dim)
