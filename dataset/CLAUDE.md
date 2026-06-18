# CLAUDE.md

## Project identity

This repository is for the MMI 711 Sequential Models for Multimedia lecture project.

The project studies lightweight temporal sequence modeling for ejection fraction regression from echocardiography videos, using EchoNet-Dynamic as the target dataset. The main research question is whether a manually implemented temporal Mamba-style sequence model can provide a lightweight and effective alternative to recurrent baselines such as LSTM and GRU for medical video regression.

The intended architecture is:

* Frame-level lightweight 2D encoder.
* Temporal sequence model over ordered frame embeddings.
* Regression head for scalar ejection fraction prediction.
* Baselines: frame-average, LSTM, GRU.
* Main model: temporal Mamba-style sequence model.
* Proposed extension: Cardiac Motion-Gated Temporal Mamba, only after explicit user approval.

## Non-negotiable rules

Do not make assumptions. If a decision affects model design, dataset loading, preprocessing, training protocol, metrics, logging, experiment naming, sweep design, or repository structure, ask the user first.

Do not write code before inspecting the repository and presenting a plan.

Do not use W&B by default. W&B support must exist behind a config flag and must be disabled by default.

Do not perform git remote operations. The user will push to GitHub.

Do not run long training jobs unless the user explicitly asks.

Do not add code comments or TODO comments.

Do not hard-code important experiment values. Use Hydra configs for important experiment settings.

Do not over-engineer. Keep the code modular, readable, and suitable for a course project.

## Preferred stack

Use:

* Python
* PyTorch
* PyTorch Lightning
* Hydra / OmegaConf
* TorchMetrics or custom metric utilities
* W&B optional logging through config
* Matplotlib or pandas for offline analysis outputs where needed

## Repository organization

Prefer this structure:

```text
configs/
  config.yaml
  data/
  model/
  trainer/
  experiment/
src/
  data/
  models/
    encoders/
    sequence/
    heads/
  losses/
  metrics/
  lightning/
  utils/
  analysis/
scripts/
  train.py
  evaluate.py
  sweep.py
  analyze_errors.py
tests/
README.md
```

Keep dataloading, models, losses, metrics, Lightning modules, training scripts, evaluation scripts, and analysis utilities separated.

## Modeling principles

All temporal models should share a compatible interface.

The frame encoder should produce a sequence of embeddings shaped like:

```text
B x T x D
```

The temporal model should consume the sequence and return temporal outputs or a video-level representation.

The regression head should predict one scalar EF value per video.

The LSTM, GRU, baseline Mamba, and proposed Mamba variant should be comparable in input format, output format, and parameter reporting.

## Experiment principles

Use the standard EchoNet-Dynamic train/validation/test split when available.

Do not assume dataset paths or file formats. Inspect available files first. If unclear, ask the user.

Report:

* MAE
* RMSE
* Pearson correlation
* Parameter count
* Inference latency or approximate inference cost
* Optional R2

Use reproducible seeds.

Save predictions, labels, residuals, and metadata for later error analysis.

## Ablation principles

Support config-driven ablations for:

* Sequence model type
* Hidden dimension
* Number of layers
* Mamba state dimension
* Mamba expansion factor if used
* Dropout
* Pooling type
* Number of sampled frames
* Comparable parameter-size groups
* Baseline Mamba versus proposed Cardiac Motion-Gated Mamba after user approval

Prefer Hydra multirun or generated sweep commands over hard-coded loops.

## Error analysis principles

The project should not only report average metrics. It should compare the kinds of mistakes made by Mamba, LSTM, and GRU.

Analyze:

* Prediction versus ground truth
* Residual distribution
* Absolute error by EF range
* Worst-case predictions
* Low-EF, mid-EF, and high-EF behavior
* Whether Mamba makes different temporal mistakes from recurrent baselines

## Novel contribution policy

The proposed novel component is Cardiac Motion-Gated Temporal Mamba.

The intuition is that EF depends on cardiac contraction-relaxation dynamics, so temporal differences between frame embeddings can provide explicit motion cues. A lightweight gate can use first-order and optionally second-order temporal differences to modulate the Mamba pathway or temporal pooling.

Do not implement this contribution until the user approves the exact mathematical and architectural design.

## Development workflow

For large tasks:

1. Inspect.
2. Plan.
3. Ask required questions.
4. Wait for approval.
5. Implement in small stages.
6. Run shape tests or smoke tests.
7. Summarize changed files.
8. Explain how to run the code.

For debugging:

1. Reproduce the error.
2. Identify the root cause.
3. Propose the minimal fix.
4. Apply the fix.
5. Run the relevant test or smoke command.

For code changes:

* Prefer small coherent edits.
* Keep imports clean.
* Avoid hidden dependencies.
* Keep scripts runnable from repository root.
