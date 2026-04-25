"""
Evaluate a saved checkpoint on FER-2013 splits; writes confusion matrix + JSON metrics.

  python -m fer_edge.evaluate --data_root data/fer2013 --checkpoint runs/fer_edge/best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fer_edge.config import TrainConfig
from fer_edge.data.fer2013 import FER2013Dataset, collate_with_pose
from fer_edge.models.fer_mobilenet import FERMobileNetV2


def _torch_load(path: str, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_eval_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


@torch.no_grad()
def run_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    tta_flip: bool = False,
):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    correct = 0
    total = 0
    for batch in tqdm(loader, leave=False):
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        logits, _ = model(x)
        if tta_flip:
            logits_f, _ = model(torch.flip(x, dims=[3]))
            logits = 0.5 * (logits + logits_f)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for t, p in zip(y.view(-1), pred.view(-1)):
            cm[int(t), int(p)] += 1
    acc = correct / max(total, 1)
    per_class = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    return {
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": per_class.tolist(),
        "num_samples": int(total),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset", type=str, default=None, choices=["fer2013", "ckextended"]
    )
    ap.add_argument("--data_root", type=str, default="data/fer2013")
    ap.add_argument("--csv_path", type=str, default=None)
    ap.add_argument("--checkpoint", type=str, default="runs/fer_edge/best.pt")
    ap.add_argument("--split", type=str, default="both", choices=["val", "test", "both"])
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--tta_flip", action="store_true")
    args = ap.parse_args()

    cfg = TrainConfig()
    dataset = args.dataset or cfg.dataset
    csv_path = args.csv_path
    if dataset in ("fer2013", "ckextended"):
        if csv_path is None:
            csv_path = (
                os.path.join(args.data_root, "fer2013.csv")
                if dataset == "fer2013"
                else os.path.join(args.data_root, "ckextended.csv")
            )
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(csv_path)
    else:
        raise ValueError(f"Unknown dataset {dataset}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = _torch_load(args.checkpoint, device)

    cfg_dict = ckpt.get("cfg", {})
    num_classes = int(cfg_dict.get("num_classes", cfg.num_classes))
    image_size = int(cfg_dict.get("image_size", cfg.image_size))
    width_mult = float(cfg_dict.get("width_mult", cfg.width_mult))

    model = FERMobileNetV2(
        num_classes=num_classes, width_mult=width_mult, pretrained=False
    )
    state = ckpt.get("ema_model", ckpt.get("model"))
    model.load_state_dict(state, strict=True)
    model.to(device)

    results = {"checkpoint": args.checkpoint, "splits": {}}
    tfm = build_eval_transform(image_size)

    if args.split in ("val", "both"):
        if dataset in ("fer2013", "ckextended"):
            ds = FER2013Dataset(csv_path, "val", transform=tfm, pose_cache_dir=None)
        dl = DataLoader(
            ds,
            batch_size=64,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_with_pose,
        )
        results["splits"]["public_test"] = run_split(
            model, dl, device, num_classes, tta_flip=args.tta_flip
        )

    if args.split in ("test", "both"):
        if dataset in ("fer2013", "ckextended"):
            ds = FER2013Dataset(csv_path, "test", transform=tfm, pose_cache_dir=None)
        dl = DataLoader(
            ds,
            batch_size=64,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_with_pose,
        )
        results["splits"]["private_test"] = run_split(
            model, dl, device, num_classes, tta_flip=args.tta_flip
        )

    print(json.dumps(results, indent=2))

    out_path = args.out or os.path.join(
        os.path.dirname(args.checkpoint), "eval_results.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
