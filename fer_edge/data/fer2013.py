import os
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


def default_transform_gray_to_rgb(image: Image.Image) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


class FER2013Dataset(Dataset):
    """
    FER-2013 from `fer2013.csv` with columns: emotion, pixels, Usage.
    Optional per-image pose vectors (yaw, pitch, roll) as .npy files
    under pose_cache_dir mirroring stem names, or index.csv mapping.
    """

    def __init__(
        self,
        csv_path: str,
        split: str,
        transform: Optional[Callable] = None,
        pose_cache_dir: Optional[str] = None,
    ):
        super().__init__()
        if split not in ("train", "val", "test", "Training", "PublicTest", "PrivateTest"):
            raise ValueError(f"Unknown split {split}")
        df = pd.read_csv(csv_path)
        usage_map = {
            "train": "Training",
            "val": "PublicTest",
            "test": "PrivateTest",
            "Training": "Training",
            "PublicTest": "PublicTest",
            "PrivateTest": "PrivateTest",
        }
        usage = usage_map[split]
        self.df = df[df["Usage"] == usage].reset_index(drop=True)
        self.transform = transform
        self.pose_cache_dir = pose_cache_dir
        self._pose_split = (
            "train"
            if usage == "Training"
            else ("val" if usage == "PublicTest" else "test")
        )

    def __len__(self) -> int:
        return len(self.df)

    def _load_pose(self, idx: int) -> Optional[torch.Tensor]:
        if not self.pose_cache_dir:
            return None
        path = os.path.join(self.pose_cache_dir, self._pose_split, f"{idx}.npy")
        if not os.path.isfile(path):
            return None
        v = np.load(path).astype(np.float32)
        if v.shape != (3,):
            return None
        return torch.from_numpy(v)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        label = int(row["emotion"])
        pixels = np.fromstring(row["pixels"], dtype=np.uint8, sep=" ")
        side = int(np.sqrt(len(pixels)))
        image = Image.fromarray(pixels.reshape(side, side), mode="L")
        image = default_transform_gray_to_rgb(image)
        if self.transform is not None:
            image = self.transform(image)
        pose = self._load_pose(idx)
        out: Dict[str, torch.Tensor] = {"image": image, "label": torch.tensor(label, dtype=torch.long)}
        if pose is not None:
            out["pose"] = pose
        return out


def collate_with_pose(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    poses = [b.get("pose") for b in batch]
    if all(p is not None for p in poses):
        pose_t = torch.stack(poses, dim=0)
        return {"image": images, "label": labels, "pose": pose_t}
    return {"image": images, "label": labels, "pose": None}
