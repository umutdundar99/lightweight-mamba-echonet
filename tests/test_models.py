from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from src.lightning.ef_module import EFRegressionModule
from src.models.build import build_model, build_sequence
from src.models.encoders.resnet_encoder import ResNetEncoder
from src.models.encoders.torchvision_encoder import TorchvisionEncoder
from src.models.sequence.frame_avg import FrameAverage
from src.models.sequence.pooling import TemporalPooling

BATCH, FRAMES, CHANNELS, SIZE = 2, 4, 3, 112
EMBED = 512


def _model_cfg() -> OmegaConf:
    return OmegaConf.create(
        {
            "name": "frame_avg",
            "pooling": "mean",
            "sequence": {"type": "frame_avg"},
            "encoder": {"type": "resnet18", "pretrained": False, "finetune": "full", "embed_dim": EMBED},
            "head": {"hidden_dim": 0, "dropout": 0.0},
        }
    )


def test_encoder_output_shape():
    encoder = ResNetEncoder(pretrained=False, embed_dim=EMBED)
    x = torch.randn(BATCH, FRAMES, CHANNELS, SIZE, SIZE)
    assert encoder(x).shape == (BATCH, FRAMES, EMBED)


def test_lightweight_encoder_output_shape():
    encoder = TorchvisionEncoder("mobilenet_v3_small", pretrained=False, embed_dim=256)
    x = torch.randn(BATCH, FRAMES, CHANNELS, SIZE, SIZE)
    assert encoder(x).shape == (BATCH, FRAMES, 256)


def test_pooling_and_frame_average():
    seq = FrameAverage(EMBED)
    pool = TemporalPooling("mean")
    x = torch.randn(BATCH, FRAMES, EMBED)
    assert seq(x).shape == (BATCH, FRAMES, EMBED)
    assert pool(seq(x)).shape == (BATCH, EMBED)


SEQUENCE_CFGS = {
    "frame_avg": {"type": "frame_avg"},
    "lstm": {"type": "lstm", "hidden_dim": 64, "num_layers": 2, "dropout": 0.1, "bidirectional": False},
    "gru": {"type": "gru", "hidden_dim": 64, "num_layers": 2, "dropout": 0.1, "bidirectional": True},
    "mamba": {"type": "mamba", "n_layers": 2, "d_state": 8, "expand_factor": 2, "d_conv": 4, "dropout": 0.1, "bidirectional": False},
    "mamba_motion_gated": {"type": "mamba_motion_gated", "n_layers": 2, "d_state": 8, "expand_factor": 2, "d_conv": 4, "dropout": 0.1, "bidirectional": False, "use_second_order": True},
}


@pytest.mark.parametrize("seq_type", list(SEQUENCE_CFGS))
def test_sequence_models_interface(seq_type: str):
    seq = build_sequence(OmegaConf.create(SEQUENCE_CFGS[seq_type]), EMBED)
    x = torch.randn(BATCH, FRAMES, EMBED)
    out = seq(x)
    assert out.shape == (BATCH, FRAMES, seq.output_dim)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("seq_type", list(SEQUENCE_CFGS))
def test_build_model_forward(seq_type: str):
    cfg = _model_cfg()
    cfg.name = seq_type
    cfg.pooling = "mean"
    cfg.sequence = OmegaConf.create(SEQUENCE_CFGS[seq_type])
    model = build_model(cfg)
    out = model(torch.randn(BATCH, FRAMES, CHANNELS, SIZE, SIZE))
    assert out.shape == (BATCH,)
    assert torch.isfinite(out).all()


def test_module_training_step():
    module = EFRegressionModule(
        model_cfg=_model_cfg(),
        optimizer_cfg=OmegaConf.create({"lr": 1e-4, "weight_decay": 1e-4, "scheduler": "cosine"}),
        ef_mean=55.0,
        ef_std=12.0,
    )
    batch = {
        "frames": torch.randn(BATCH, FRAMES, CHANNELS, SIZE, SIZE),
        "ef": torch.tensor([60.0, 40.0]),
        "filename": ["a", "b"],
    }
    loss = module.training_step(batch, 0)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
