"""
Create paper-ready visualizations (PNG) from training/eval artifacts.

Examples (PowerShell):
  python -m fer_edge.visualize --run_dir "runs\\ckextended_fast" --split public_test
  python -m fer_edge.visualize --run_dir "runs\\ckextended_fast" --split private_test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

import numpy as np


def _pretty_emotion_labels(n: int) -> List[str]:
    # Defaults: FER2013 7-class order + CK+ extended (adds contempt).
    base7 = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    if n == 7:
        return base7
    if n == 8:
        return base7 + ["contempt"]
    return [f"class_{i}" for i in range(n)]


def _plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str,
    out_path: Path,
    normalize: bool,
):
    import matplotlib.pyplot as plt

    cm = cm.astype(np.float64)
    if normalize:
        denom = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_plot = cm / denom
    else:
        cm_plot = cm

    fig_w = max(6.5, 0.6 * len(labels))
    fig_h = max(5.5, 0.55 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")

    # Annotate cells (kept readable by thresholding)
    thresh = cm_plot.max() * 0.6 if cm_plot.size else 0.0
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            v = cm_plot[i, j]
            txt = f"{v:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > thresh else "black",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_history(history: List[dict], out_path: Path):
    import matplotlib.pyplot as plt

    epochs = [int(h["epoch"]) for h in history if "epoch" in h]
    train_loss = [float(h["train_loss"]) for h in history if h.get("train_loss") is not None]
    val_acc = [h.get("val_acc") for h in history]
    val_acc = [float(v) if v is not None else np.nan for v in val_acc]

    fig, ax1 = plt.subplots(figsize=(7.0, 4.0), dpi=200)
    ax1.plot(epochs[: len(train_loss)], train_loss, label="Train loss", color="#1f77b4")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(epochs, val_acc, label="Val accuracy", color="#d62728")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.0)

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best", frameon=True)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--split", type=str, default="private_test", choices=["public_test", "private_test"])
    ap.add_argument("--labels", type=str, default=None, help="Comma-separated class names (optional).")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    eval_path = run_dir / "eval_results.json"
    hist_path = run_dir / "history.json"
    if not eval_path.is_file():
        raise FileNotFoundError(f"Missing {eval_path}")

    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    split_data = eval_data.get("splits", {}).get(args.split)
    if not split_data:
        raise ValueError(f"Split {args.split} not found in {eval_path}")

    cm = np.array(split_data["confusion_matrix"], dtype=np.int64)
    n = int(cm.shape[0])

    if args.labels:
        labels = [s.strip() for s in args.labels.split(",") if s.strip()]
        if len(labels) != n:
            raise ValueError(f"--labels has {len(labels)} names but confusion matrix is {n}x{n}")
    else:
        labels = _pretty_emotion_labels(n)

    acc = float(split_data.get("accuracy", 0.0))
    title_base = f"{args.split} confusion matrix (acc={acc*100:.2f}%)"

    _plot_confusion_matrix(
        cm,
        labels,
        title=title_base,
        out_path=run_dir / f"cm_{args.split}_counts.png",
        normalize=False,
    )
    _plot_confusion_matrix(
        cm,
        labels,
        title=title_base + " — normalized",
        out_path=run_dir / f"cm_{args.split}_normalized.png",
        normalize=True,
    )

    if hist_path.is_file():
        with open(hist_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        if isinstance(history, list) and history:
            _plot_history(history, out_path=run_dir / "training_curve.png")

    print("Wrote:")
    print(str(run_dir / f"cm_{args.split}_counts.png"))
    print(str(run_dir / f"cm_{args.split}_normalized.png"))
    if hist_path.is_file():
        print(str(run_dir / "training_curve.png"))


if __name__ == "__main__":
    main()

