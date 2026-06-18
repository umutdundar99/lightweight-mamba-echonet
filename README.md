# Temporal Mamba for Ejection Fraction Regression

Lightweight temporal sequence modeling for ejection fraction (EF) regression from
EchoNet-Dynamic echocardiography videos. A pretrained ResNet18 frame encoder produces
per-frame embeddings, a temporal sequence model processes the ordered embeddings, and a
regression head predicts a single scalar EF value.

The temporal model is swappable behind a common interface so the models can be compared
at matched parameter budgets:

- `frame_avg` — non-sequential baseline (temporal mean of frame embeddings)
- `lstm` / `gru` — recurrent baselines (`nn.LSTM` / `nn.GRU`)
- `mamba` — selective state-space temporal model (`mambapy`, pure PyTorch)

## Setup

PyTorch (CUDA build), torchvision, and PyTorch Lightning are expected to be installed.
The project uses a local virtual environment at `.venv`:

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On a fresh machine, install the CUDA Torch build first from the official index:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data layout

```text
Videos/*.avi                 # echocardiography videos
dataset/FileList.csv         # FileName, EF, ESV, EDV, ..., Split (TRAIN/VAL/TEST)
dataset/VolumeTracings.csv   # left-ventricle tracings (ES/ED frames)
```

Paths are configured in `configs/data/echonet.yaml` and resolved relative to the
repository root. EF is z-scored internally using train-split statistics; all reported
metrics are in native EF percentage units.

## Training

```bash
.venv/Scripts/python.exe scripts/train.py model=mamba
.venv/Scripts/python.exe scripts/train.py model=lstm
.venv/Scripts/python.exe scripts/train.py model=gru
.venv/Scripts/python.exe scripts/train.py model=frame_avg
```

Quick smoke run (a couple of batches, FP32):

```bash
.venv/Scripts/python.exe scripts/train.py trainer=smoke data.batch_size=4 data.num_workers=2
```

Common overrides: `data.num_frames=16`, `model.pooling=last`, `model.sequence.bidirectional=true`,
`model.sequence.hidden_dim=128`, `model.encoder.finetune=freeze`, `seed=7`.

Lightweight encoder presets can replace ResNet18 with smaller trainable backbones:
`model/encoder=efficientnet_b0`, `model/encoder=mobilenet_v3_large`,
`model/encoder=mobilenet_v3_small`, `model/encoder=mobilenet_v2`, or
`model/encoder=shufflenet_v2_x1_0`.

Experiment presets bundle a model selection: `+experiment=mamba`.

## Evaluation

```bash
.venv/Scripts/python.exe scripts/evaluate.py eval.ckpt_path=outputs/<run>/checkpoints/best.ckpt eval.split=test
```

Writes `eval_results/predictions_<model>_<split>.csv` (filename, y_true, y_pred, residual,
abs_error, ef_bucket) and `eval_results/metrics_<model>_<split>.json` (MAE, RMSE, Pearson,
R2, parameter count, inference latency).

## Error analysis

```bash
.venv/Scripts/python.exe scripts/analyze_errors.py --predictions-dir eval_results --output-dir analysis
```

Produces prediction-vs-truth scatter plots, residual distributions, mean absolute error by
EF range (low/mid/high), worst-case tables, a cross-model metrics table, and a residual
correlation matrix.

## Sweeps and ablations

Sweeps are config-driven; `scripts/sweep.py` generates Hydra commands from a spec and
optionally launches them.

```bash
.venv/Scripts/python.exe scripts/sweep.py --spec configs/sweep/model_comparison.yaml
.venv/Scripts/python.exe scripts/sweep.py --spec configs/sweep/param_matched.yaml --launch
```

Available specs: `model_comparison`, `mamba_ablation`, `mamba_capacity`,
`recurrent_ablation`, `frames_pooling`, `param_matched`.

## Repository structure

```text
configs/   Hydra groups: data, model (+encoder, +head), trainer, optimizer, logger, experiment, sweep
src/       data pipeline, models, losses, metrics, Lightning module, utilities, analysis
scripts/   train / evaluate / sweep / analyze_errors
tests/     shape, model, and analysis tests
```

## Logging

A CSV logger is used by default (offline). Weights & Biases is opt-in:

```bash
.venv/Scripts/python.exe scripts/train.py logger=wandb   # requires `pip install wandb`
```

## Tests

```bash
.venv/Scripts/python.exe -m pytest -q
```
