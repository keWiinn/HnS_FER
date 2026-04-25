# FER-Edge: Lightweight Pose-Robust Facial Emotion Recognition

`FER-Edge` is an edge-oriented facial emotion recognition project built with PyTorch.  
It combines a lightweight `MobileNetV2` backbone with:

- a supervised emotion classification head,
- an auxiliary head-pose regression head,
- and a trainable emotion-correlation loss that models inter-class relationships.

The repository supports end-to-end training, evaluation, and visualization for FER-style CSV datasets (FER2013 format and CK+ extended format).

---

## Table of Contents

- [Project Goals](#project-goals)
- [Core Features](#core-features)
- [Repository Structure](#repository-structure)
- [Architecture](#architecture)
- [Mermaid Architecture Diagram (Colorful)](#mermaid-architecture-diagram-colorful)
- [Data Format and Splits](#data-format-and-splits)
- [Installation](#installation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Configuration Reference](#configuration-reference)
- [Model Artifacts and Outputs](#model-artifacts-and-outputs)
- [Current Results Snapshot](#current-results-snapshot)
- [Troubleshooting](#troubleshooting)
- [Roadmap Ideas](#roadmap-ideas)

---

## Project Goals

- Build a practical FER pipeline that can run efficiently on constrained hardware.
- Improve class discrimination with correlation-aware supervision.
- Optionally leverage pose targets (yaw, pitch, roll) to improve robustness.
- Keep the code modular for experimentation (augments, mix strategies, EMA, pruning, quantization export).

---

## Core Features

- **Backbone**: ImageNet-pretrained `MobileNetV2`.
- **Dual-head model**:
  - Emotion logits (`num_classes`, default 7).
  - Pose regression (`3` values: yaw/pitch/roll).
- **Multi-term loss**:
  - Cross-entropy (with label smoothing).
  - Emotion correlation penalty (`EmotionCorrelationLoss`).
  - Optional pose SmoothL1 loss.
- **Training utilities**:
  - Exponential Moving Average (EMA) of model weights.
  - Cosine annealing LR scheduler.
  - Optional weighted sampling for imbalance.
  - Optional MixUp/CutMix.
  - Optional stronger augmentation pipeline.
- **Deployment-oriented extras**:
  - Optional structured-like channel pruning on pointwise convs.
  - Optional dynamic INT8 quantization export (linear layers).
- **Post-training analysis**:
  - JSON evaluation artifacts (accuracy, confusion matrix, per-class accuracy).
  - Plot generation for confusion matrices and training curves.

---

## Repository Structure

```text
hns/
|-- fer_edge/
|   |-- __init__.py
|   |-- config.py                    # TrainConfig dataclass
|   |-- train.py                     # Training entrypoint
|   |-- evaluate.py                  # Checkpoint evaluation entrypoint
|   |-- visualize.py                 # Plot/figure generation from artifacts
|   |-- data/
|   |   |-- __init__.py
|   |   `-- fer2013.py               # CSV-backed dataset + collate
|   |-- models/
|   |   |-- __init__.py
|   |   `-- fer_mobilenet.py         # Backbone + heads + pruning helpers
|   |-- losses/
|   |   |-- __init__.py
|   |   `-- correlation_loss.py      # Correlation + multitask loss
|   `-- utils/
|       |-- __init__.py
|       `-- ema.py                   # EMA shadow model utility
|-- data/
|   `-- ckextended.csv               # Example dataset CSV (large)
|-- runs/
|   |-- fer_edge/                    # Example run outputs
|   |-- ckextended_fast/             # Example CK+ run outputs
|   `-- ckextended_smoketest/
`-- requirements.txt
```

---

## Architecture

### High-Level Pipeline

1. Read FER-format CSV and filter by split (`Training`, `PublicTest`, `PrivateTest`).
2. Convert grayscale pixel strings into PIL images, then RGB tensors via transform stack.
3. Feed images to `FERMobileNetV2`.
4. Produce:
   - Emotion logits (primary task).
   - Pose predictions (auxiliary task).
5. Compute multitask loss:
   - CE + Correlation + optional Pose.
6. Optimize with AdamW + cosine schedule, optionally maintain EMA weights.
7. Save best checkpoint + history + optional correlation matrix and quantized stub.
8. Evaluate on val/test and generate confusion matrix artifacts.

### Main Components

- **Dataset layer** (`fer_edge/data/fer2013.py`)
  - Parses CSV rows (`emotion`, `pixels`, `Usage`).
  - Supports optional pose cache per sample (`.npy` vectors).
  - Custom collate keeps pose optional but batch-compatible.

- **Model layer** (`fer_edge/models/fer_mobilenet.py`)
  - MobileNetV2 backbone features.
  - Emotion head: dropout + linear classifier.
  - Pose head: MLP regressor to 3D pose.

- **Loss layer** (`fer_edge/losses/correlation_loss.py`)
  - Trainable class relation matrix `C` (diagonal masked).
  - Correlation term discourages probability mass on confusable non-target classes.
  - Combined with CE and optional pose regression.

- **Training engine** (`fer_edge/train.py`)
  - Config/CLI override handling.
  - Data loading and augment setup.
  - Optional weighted sampler + mix strategies.
  - EMA, scheduler, checkpointing, optional pruning and quantization export.

- **Evaluation/visualization**
  - `evaluate.py`: split-level metrics and confusion matrices in JSON.
  - `visualize.py`: normalized/count confusion matrix plots + training curve PNG.

---

## Data Format and Splits

Expected CSV schema:

- `emotion`: integer class id.
- `pixels`: flattened grayscale pixel string separated by spaces.
- `Usage`: split indicator (`Training`, `PublicTest`, `PrivateTest`).

Split mapping in code:

- `train` -> `Training`
- `val` -> `PublicTest`
- `test` -> `PrivateTest`

Optional pose supervision:

- If enabled, pose vectors are loaded from:
  - `{pose_cache_dir}/train/{idx}.npy`
  - `{pose_cache_dir}/val/{idx}.npy`
  - `{pose_cache_dir}/test/{idx}.npy`
- Each pose file must be shape `(3,)` float32.

---

## Installation

### 1) Create environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

Dependencies include:

- `torch`, `torchvision`
- `numpy`, `pandas`
- `Pillow`
- `tqdm`
- `matplotlib`

---

## Training

Base command:

```powershell
python -m fer_edge.train --data_root data/fer2013
```

Important CLI options:

- `--dataset fer2013|ckextended`
- `--data_root <path>`
- `--csv_path <path>`
- `--epochs <int>`
- `--batch_size <int>`
- `--lr <float>`
- `--lambda_corr <float>`
- `--lambda_pose <float>`
- `--save_dir <path>`
- `--strong_aug`
- `--use_weighted_sampler`
- `--mixup_alpha <float>`
- `--cutmix_alpha <float>`
- `--tta_flip`
- `--tta_val`
- `--eval_interval <int>`
- `--prune_amount <float>`
- `--quantize_export`
- `--device cuda|cpu`

Example (accuracy-focused training):

```powershell
python -m fer_edge.train `
  --dataset fer2013 `
  --data_root data/fer2013 `
  --epochs 80 `
  --batch_size 64 `
  --lr 3e-4 `
  --strong_aug `
  --random_erasing_p 0.2 `
  --use_weighted_sampler `
  --mixup_alpha 0.2 `
  --cutmix_alpha 0.2 `
  --tta_val `
  --eval_interval 1 `
  --save_dir runs/fer_edge_exp1
```

---

## Evaluation

Evaluate a checkpoint on val/test splits:

```powershell
python -m fer_edge.evaluate `
  --data_root data/fer2013 `
  --checkpoint runs/fer_edge/best.pt `
  --split both `
  --tta_flip
```

Output JSON defaults to:

- `runs/<run_dir>/eval_results.json` (or custom `--out` path).

Each split reports:

- `accuracy`
- `confusion_matrix`
- `per_class_accuracy`
- `num_samples`

---

## Visualization

Generate confusion matrix and training curve figures:

```powershell
python -m fer_edge.visualize --run_dir "runs\ckextended_fast" --split public_test
python -m fer_edge.visualize --run_dir "runs\ckextended_fast" --split private_test
```

Produces:

- `cm_<split>_counts.png`
- `cm_<split>_normalized.png`
- `training_curve.png` (if `history.json` is present)

---

## Configuration Reference

Default training configuration is defined in `fer_edge/config.py` (`TrainConfig`):

- `dataset="fer2013"`
- `data_root="data/fer2013"`
- `pose_cache_dir="data/fer2013_pose_cache"`
- `num_classes=7`
- `image_size=224`
- `batch_size=64`
- `epochs=80`
- `lr=3e-4`
- `weight_decay=1e-4`
- `lambda_corr=0.15`
- `lambda_pose=0.2`
- `label_smoothing=0.08`
- `use_model_ema=True`
- `ema_decay=0.999`
- `num_workers=4`
- `seed=42`
- `save_dir="runs/fer_edge"`
- `backbone="mobilenet_v2"`
- `width_mult=1.0`
- `affine_rotate_deg=30.0`
- `perspective_scale=0.2`
- `prune_amount=0.0`
- `quantize_export=False`
- `device="cuda"`

Accuracy extras (default off):

- `strong_aug=False`
- `random_erasing_p=0.0`
- `use_weighted_sampler=False`
- `mixup_alpha=0.0`
- `cutmix_alpha=0.0`
- `mix_prob=1.0`
- `tta_flip=False`
- `eval_interval=1`
- `tta_val=False`

---

## Model Artifacts and Outputs

A typical run directory contains:

- `best.pt`  
  Best checkpoint by validation accuracy; includes model state, optional EMA state, config snapshot, and epoch/metric metadata.
- `history.json`  
  Per-epoch training history with `train_loss` and optional `val_acc`.
- `eval_results.json`  
  Evaluation report with split metrics.
- `emotion_correlation_matrix.npy`  
  Exported learned inter-class correlation matrix.
- `quantized_stub.pt` (optional)  
  Dynamic INT8-exported state dict for linear layers.

---

## Current Results Snapshot

From available run artifacts:

- `runs/fer_edge/eval_val_fast.json`
  - Public test accuracy: **0.6144**
- `runs/fer_edge/eval_test_fast.json`
  - Private test accuracy: **0.6094**
- `runs/fer_edge/eval_results.json`
  - Public test accuracy: **0.5715**
  - Private test accuracy: **0.5620**
- `runs/ckextended_fast/eval_results.json`
  - Public test accuracy: **0.8352**
  - Private test accuracy: **0.8526**

> Note: `runs/fer_edge` appears to contain multiple evaluation outputs from different checkpoints/settings (`eval_results.json` vs `eval_*_fast.json`). Keep run naming consistent for clean experiment tracking.

---

## Troubleshooting

- **`FileNotFoundError` for CSV**  
  Ensure `--data_root` and `--csv_path` are correct, and CSV name matches dataset (`fer2013.csv` or `ckextended.csv`).

- **CUDA not used**  
  If `device="cuda"` but GPU is unavailable, code falls back to CPU. Verify with `torch.cuda.is_available()`.

- **Pose loss never appears**  
  Pose files may be missing or malformed; ensure `(3,)` `.npy` vectors exist for split/index paths.

- **Low minority-class performance**  
  Try `--use_weighted_sampler`, stronger augments, and/or MixUp/CutMix.

- **Inconsistent results between runs**  
  Keep seed fixed and track exact CLI/config in run metadata.

---

## Roadmap Ideas

- Add TensorBoard/W&B logging.
- Add precision/recall/F1 and macro metrics to evaluation.
- Add automated experiment registry and checkpoint naming scheme.
- Add ONNX/TorchScript export with latency benchmarking scripts.
- Add k-fold support for small datasets like CK+.

