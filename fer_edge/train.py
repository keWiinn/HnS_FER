"""
Train FER-MobileNetV2 with emotion-correlation loss, optional pose supervision,
and paper-style augmentations. Run from repo root:

  python -m fer_edge.train --data_root path/to/fer2013
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fer_edge.config import TrainConfig
from fer_edge.data.fer2013 import FER2013Dataset, collate_with_pose
from fer_edge.losses.correlation_loss import EmotionCorrelationLoss, MultiTaskFERLoss
from fer_edge.models.fer_mobilenet import FERMobileNetV2, prune_mobilenet_blocks
from fer_edge.utils.ema import ModelEMA


def _load_ckpt(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _rand_bbox(h: int, w: int, lam: float):
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    x1 = np.clip(cx - cut_w // 2, 0, w)
    y1 = np.clip(cy - cut_h // 2, 0, h)
    x2 = np.clip(cx + cut_w // 2, 0, w)
    y2 = np.clip(cy + cut_h // 2, 0, h)
    return x1, y1, x2, y2


def maybe_mix_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    pose_t: Optional[torch.Tensor],
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
):
    """Returns (x, y_a, y_b, lam, pose_t_mixed). If lam==1 -> no mixing."""
    if (mixup_alpha <= 0 and cutmix_alpha <= 0) or np.random.rand() > mix_prob:
        return x, y, y, 1.0, pose_t

    do_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or np.random.rand() < 0.5)
    alpha = cutmix_alpha if do_cutmix else mixup_alpha
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    y_a, y_b = y, y[idx]

    if do_cutmix:
        _, _, h, w = x.shape
        x1, y1, x2, y2 = _rand_bbox(h, w, lam)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
    else:
        x = lam * x + (1.0 - lam) * x[idx]

    pose_m = None
    if pose_t is not None:
        pose_m = lam * pose_t + (1.0 - lam) * pose_t[idx]
    return x, y_a, y_b, lam, pose_m


def build_transforms(cfg: TrainConfig, train: bool):
    if train:
        if cfg.strong_aug:
            ops = [
                transforms.RandomResizedCrop(
                    (cfg.image_size, cfg.image_size),
                    scale=(0.85, 1.0),
                    ratio=(0.9, 1.1),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.TrivialAugmentWide(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
            if cfg.random_erasing_p > 0:
                ops.append(
                    transforms.RandomErasing(
                        p=cfg.random_erasing_p,
                        scale=(0.02, 0.2),
                        ratio=(0.3, 3.3),
                        value="random",
                    )
                )
            return transforms.Compose(ops)

        return transforms.Compose(
            [
                transforms.Resize((cfg.image_size, cfg.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=cfg.affine_rotate_deg,
                    translate=(0.06, 0.06),
                    scale=(0.88, 1.12),
                    shear=12,
                ),
                transforms.ColorJitter(0.12, 0.12, 0.12, 0.04),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, tta_flip: bool = False
) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        logits, _ = model(x)
        if tta_flip:
            logits_f, _ = model(torch.flip(x, dims=[3]))
            logits = 0.5 * (logits + logits_f)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def maybe_quantize(model: nn.Module, example: torch.Tensor, device: torch.device):
    try:
        model_cpu = model.cpu()
        x = example.cpu()
        qmodel = torch.quantization.quantize_dynamic(
            model_cpu, {nn.Linear}, dtype=torch.qint8
        )
        with torch.no_grad():
            _ = qmodel(x)
        size_mb = sum(p.numel() * p.element_size() for p in qmodel.parameters()) / (
            1024 * 1024
        )
        return qmodel, size_mb
    except Exception:
        return None, None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset", type=str, default=None, choices=["fer2013", "ckextended"]
    )
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--csv_path", type=str, default=None)
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lambda_corr", type=float, default=None)
    p.add_argument("--lambda_pose", type=float, default=None)
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--prune_amount", type=float, default=None)
    p.add_argument("--quantize_export", action="store_true")
    p.add_argument("--strong_aug", action="store_true")
    p.add_argument("--random_erasing_p", type=float, default=None)
    p.add_argument("--use_weighted_sampler", action="store_true")
    p.add_argument("--mixup_alpha", type=float, default=None)
    p.add_argument("--cutmix_alpha", type=float, default=None)
    p.add_argument("--mix_prob", type=float, default=None)
    p.add_argument("--tta_flip", action="store_true")
    p.add_argument("--tta_val", action="store_true")
    p.add_argument("--eval_interval", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = TrainConfig()
    if args.dataset:
        cfg.dataset = args.dataset
    if args.data_root:
        cfg.data_root = args.data_root
    if args.csv_path:
        csv_path = args.csv_path
    else:
        csv_path = None
    if args.image_size is not None:
        cfg.image_size = args.image_size
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.lambda_corr is not None:
        cfg.lambda_corr = args.lambda_corr
    if args.lambda_pose is not None:
        cfg.lambda_pose = args.lambda_pose
    if args.save_dir:
        cfg.save_dir = args.save_dir
    if args.prune_amount is not None:
        cfg.prune_amount = args.prune_amount
    if args.quantize_export:
        cfg.quantize_export = True
    if args.strong_aug:
        cfg.strong_aug = True
    if args.random_erasing_p is not None:
        cfg.random_erasing_p = args.random_erasing_p
    if args.use_weighted_sampler:
        cfg.use_weighted_sampler = True
    if args.mixup_alpha is not None:
        cfg.mixup_alpha = args.mixup_alpha
    if args.cutmix_alpha is not None:
        cfg.cutmix_alpha = args.cutmix_alpha
    if args.mix_prob is not None:
        cfg.mix_prob = args.mix_prob
    if args.tta_flip:
        cfg.tta_flip = True
    if args.tta_val:
        cfg.tta_val = True
    if args.eval_interval is not None:
        cfg.eval_interval = max(int(args.eval_interval), 1)
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.device:
        cfg.device = args.device

    set_seed(cfg.seed)
    if cfg.dataset in ("fer2013", "ckextended"):
        if csv_path is None:
            csv_path = (
                os.path.join(cfg.data_root, "fer2013.csv")
                if cfg.dataset == "fer2013"
                else os.path.join(cfg.data_root, "ckextended.csv")
            )
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Missing CSV: {csv_path}")
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset}")

    if cfg.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    if cfg.dataset in ("fer2013", "ckextended"):
        # Infer number of classes from CSV labels (works for 7-class FER2013 and 8-class CK+ extended).
        import pandas as pd

        _df = pd.read_csv(csv_path)
        cfg.num_classes = int(_df["emotion"].max()) + 1
        train_ds = FER2013Dataset(
            csv_path,
            "train",
            transform=build_transforms(cfg, True),
            pose_cache_dir=cfg.pose_cache_dir,
        )
        val_ds = FER2013Dataset(
            csv_path,
            "val",
            transform=build_transforms(cfg, False),
            pose_cache_dir=cfg.pose_cache_dir,
        )
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset}")

    if cfg.use_weighted_sampler:
        if cfg.dataset in ("fer2013", "ckextended"):
            labels = train_ds.df["emotion"].astype(int).to_numpy()
        counts = np.bincount(labels, minlength=cfg.num_classes).astype(np.float64)
        weights = 1.0 / np.maximum(counts, 1.0)
        sample_w = torch.from_numpy(weights[labels]).double()
        sampler = WeightedRandomSampler(
            weights=sample_w, num_samples=len(sample_w), replacement=True
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_with_pose,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_with_pose,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_with_pose,
    )

    model = FERMobileNetV2(
        num_classes=cfg.num_classes,
        width_mult=cfg.width_mult,
        pretrained=True,
    ).to(device)

    criterion = MultiTaskFERLoss(
        num_classes=cfg.num_classes,
        lambda_corr=cfg.lambda_corr,
        lambda_pose=cfg.lambda_pose,
        label_smoothing=cfg.label_smoothing,
    ).to(device)

    optimizer = AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    ema: Optional[ModelEMA] = None
    if cfg.use_model_ema:
        ema = ModelEMA(model, decay=cfg.ema_decay)

    os.makedirs(cfg.save_dir, exist_ok=True)
    best_acc = 0.0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}")
        for batch in pbar:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            pose_t = batch.get("pose")
            if pose_t is not None:
                pose_t = pose_t.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            x_m, y_a, y_b, lam, pose_t_m = maybe_mix_batch(
                x,
                y,
                pose_t,
                mixup_alpha=cfg.mixup_alpha,
                cutmix_alpha=cfg.cutmix_alpha,
                mix_prob=cfg.mix_prob,
            )
            logits, pose_p = model(x_m)
            if lam == 1.0:
                loss, parts = criterion(logits, y, pose_p, pose_t_m)
            else:
                loss_a, parts_a = criterion(logits, y_a, pose_p, pose_t_m)
                loss_b, parts_b = criterion(logits, y_b, pose_p, pose_t_m)
                loss = lam * loss_a + (1.0 - lam) * loss_b
                parts = {
                    "ce": lam * parts_a["ce"] + (1.0 - lam) * parts_b["ce"],
                    "corr": lam * parts_a["corr"] + (1.0 - lam) * parts_b["corr"],
                }
                if "pose" in parts_a and "pose" in parts_b:
                    parts["pose"] = lam * parts_a["pose"] + (1.0 - lam) * parts_b["pose"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            running += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(
                loss=f"{running/n:.4f}",
                ce=f"{float(parts['ce']):.4f}",
            )

        scheduler.step()
        val_acc = None
        if (epoch % cfg.eval_interval == 0) or (epoch == cfg.epochs):
            eval_model = ema.module() if ema is not None else model
            # For speed, only enable flip-TTA during training if explicitly requested.
            do_tta = bool(cfg.tta_val or cfg.tta_flip)
            val_acc = evaluate(eval_model, val_loader, device, tta_flip=do_tta)
        train_loss = running / max(n, 1)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc}
        )
        if val_acc is None:
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}")
        else:
            print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc is not None and val_acc > best_acc:
            best_acc = val_acc
            ckpt = {
                "model": model.state_dict(),
                "criterion_corr": criterion.corr.state_dict(),
                "cfg": cfg.__dict__,
                "val_acc": val_acc,
                "epoch": epoch,
            }
            if ema is not None:
                ckpt["ema_model"] = ema.module().state_dict()
            torch.save(ckpt, os.path.join(cfg.save_dir, "best.pt"))

    with open(os.path.join(cfg.save_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    best_path = os.path.join(cfg.save_dir, "best.pt")
    if os.path.isfile(best_path):
        fc = _load_ckpt(best_path, "cpu")
        if "criterion_corr" in fc:
            ec = EmotionCorrelationLoss(cfg.num_classes, cfg.lambda_corr)
            ec.load_state_dict(fc["criterion_corr"])
            np.save(
                os.path.join(cfg.save_dir, "emotion_correlation_matrix.npy"),
                ec.matrix().detach().cpu().numpy(),
            )

    print(f"Best val accuracy: {best_acc:.4f} (PublicTest split)")

    if cfg.prune_amount > 0:
        prune_mobilenet_blocks(model, cfg.prune_amount)
        if ema is not None:
            prune_mobilenet_blocks(ema.module(), cfg.prune_amount)
        eval_model = ema.module() if ema is not None else model
        acc_after = evaluate(eval_model, val_loader, device)
        print(f"Val acc after pruning: {acc_after:.4f}")

    if cfg.quantize_export:
        eval_model = ema.module() if ema is not None else model
        eval_model.eval()
        ex = next(iter(val_loader))["image"][:1]
        qm, mb = maybe_quantize(eval_model, ex, device)
        if qm is not None:
            print(f"Dynamic INT8 (Linear) approximate size: {mb:.2f} MB")
            torch.save(qm.state_dict(), os.path.join(cfg.save_dir, "quantized_stub.pt"))


if __name__ == "__main__":
    main()
