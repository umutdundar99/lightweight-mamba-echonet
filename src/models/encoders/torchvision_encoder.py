from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    ShuffleNet_V2_X1_0_Weights,
    efficientnet_b0,
    mobilenet_v2,
    mobilenet_v3_large,
    mobilenet_v3_small,
    shufflenet_v2_x1_0,
)

_FINETUNE_MODES = ("full", "freeze", "last_block")

_MODEL_REGISTRY = {
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights),
    "mobilenet_v2": (mobilenet_v2, MobileNet_V2_Weights),
    "mobilenet_v3_large": (mobilenet_v3_large, MobileNet_V3_Large_Weights),
    "mobilenet_v3_small": (mobilenet_v3_small, MobileNet_V3_Small_Weights),
    "shufflenet_v2_x1_0": (shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights),
}


def supported_torchvision_encoders() -> tuple[str, ...]:
    return tuple(_MODEL_REGISTRY)


def _first_linear_in_features(module: nn.Module) -> int:
    for child in module.modules():
        if isinstance(child, nn.Linear):
            return child.in_features
    raise ValueError("classifier does not contain a linear layer")


class TorchvisionEncoder(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        finetune: str = "full",
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        if model_name not in _MODEL_REGISTRY:
            raise ValueError(f"unknown torchvision encoder '{model_name}'")
        if finetune not in _FINETUNE_MODES:
            raise ValueError(f"unknown finetune mode '{finetune}', expected one of {_FINETUNE_MODES}")

        constructor, weights_enum = _MODEL_REGISTRY[model_name]
        weights = weights_enum.DEFAULT if pretrained else None
        backbone = constructor(weights=weights)
        self.feature_dim = self._remove_classifier(backbone)
        self.backbone = backbone
        self.embed_dim = embed_dim
        self.proj = nn.Identity() if embed_dim == self.feature_dim else nn.Linear(self.feature_dim, embed_dim)
        self._apply_finetune(finetune)

    def _remove_classifier(self, backbone: nn.Module) -> int:
        if hasattr(backbone, "classifier"):
            feature_dim = _first_linear_in_features(backbone.classifier)
            backbone.classifier = nn.Identity()
            return feature_dim
        if hasattr(backbone, "fc"):
            feature_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
            return feature_dim
        raise ValueError("unsupported torchvision model head")

    def _apply_finetune(self, mode: str) -> None:
        if mode == "full":
            return
        for param in self.backbone.parameters():
            param.requires_grad = False
        if mode == "last_block":
            self._unfreeze_last_block()

    def _unfreeze_last_block(self) -> None:
        if hasattr(self.backbone, "features"):
            for param in self.backbone.features[-1].parameters():
                param.requires_grad = True
            return
        if hasattr(self.backbone, "stage4"):
            for param in self.backbone.stage4.parameters():
                param.requires_grad = True
            for param in self.backbone.conv5.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        feats = self.proj(self.backbone(x.reshape(b * t, c, h, w)))
        return feats.reshape(b, t, self.embed_dim)
