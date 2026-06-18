from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from src.models.encoders.resnet_encoder import ResNetEncoder
from src.models.encoders.torchvision_encoder import TorchvisionEncoder, supported_torchvision_encoders
from src.models.heads.regression_head import RegressionHead
from src.models.sequence.base import SequenceModel
from src.models.sequence.frame_avg import FrameAverage
from src.models.sequence.gru import GRUSequence
from src.models.sequence.lstm import LSTMSequence
from src.models.sequence.mamba import MambaSequence
from src.models.sequence.mamba_motion_gated import MotionGatedMambaSequence
from src.models.sequence.pooling import TemporalPooling


def build_encoder(cfg: DictConfig) -> ResNetEncoder:
    if cfg.type == "resnet18":
        return ResNetEncoder(pretrained=cfg.pretrained, finetune=cfg.finetune, embed_dim=cfg.embed_dim)
    if cfg.type in supported_torchvision_encoders():
        return TorchvisionEncoder(
            model_name=cfg.type,
            pretrained=cfg.pretrained,
            finetune=cfg.finetune,
            embed_dim=cfg.embed_dim,
        )
    raise ValueError(f"unknown encoder type '{cfg.type}'")


def build_sequence(cfg: DictConfig, input_dim: int) -> SequenceModel:
    if cfg.type == "frame_avg":
        return FrameAverage(input_dim)
    if cfg.type == "lstm":
        return LSTMSequence(
            input_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            bidirectional=cfg.bidirectional,
        )
    if cfg.type == "gru":
        return GRUSequence(
            input_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            bidirectional=cfg.bidirectional,
        )
    if cfg.type == "mamba":
        return MambaSequence(
            input_dim,
            n_layers=cfg.n_layers,
            d_state=cfg.d_state,
            expand_factor=cfg.expand_factor,
            d_conv=cfg.d_conv,
            dropout=cfg.dropout,
            bidirectional=cfg.bidirectional,
        )
    if cfg.type == "mamba_motion_gated":
        return MotionGatedMambaSequence(
            input_dim,
            n_layers=cfg.n_layers,
            d_state=cfg.d_state,
            expand_factor=cfg.expand_factor,
            d_conv=cfg.d_conv,
            dropout=cfg.dropout,
            bidirectional=cfg.bidirectional,
            use_second_order=cfg.use_second_order,
        )
    raise ValueError(f"unknown sequence type '{cfg.type}'")


class EFModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        sequence: SequenceModel,
        pooling: TemporalPooling,
        head: RegressionHead,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.sequence = sequence
        self.pooling = pooling
        self.head = head

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        embeddings = self.encoder(frames)
        outputs = self.sequence(embeddings)
        pooled = self.pooling(outputs)
        return self.head(pooled)


def build_model(cfg: DictConfig) -> EFModel:
    cfg = OmegaConf.create(cfg)
    encoder = build_encoder(cfg.encoder)
    sequence = build_sequence(cfg.sequence, encoder.embed_dim)
    pooling = TemporalPooling(cfg.pooling)
    head = RegressionHead(sequence.output_dim, hidden_dim=cfg.head.hidden_dim, dropout=cfg.head.dropout)
    return EFModel(encoder, sequence, pooling, head)
