"""Default hyperparameters aligned with the paper + optional accuracy-focused extras."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrainConfig:
    dataset: str = "fer2013"  # "fer2013" | "ckextended"
    data_root: str = "data/fer2013"
    pose_cache_dir: Optional[str] = "data/fer2013_pose_cache"
    num_classes: int = 7
    image_size: int = 224
    batch_size: int = 64
    epochs: int = 80
    lr: float = 3e-4
    weight_decay: float = 1e-4
    lambda_corr: float = 0.15
    lambda_pose: float = 0.2
    label_smoothing: float = 0.08
    use_model_ema: bool = True
    ema_decay: float = 0.999
    num_workers: int = 4
    seed: int = 42
    save_dir: str = "runs/fer_edge"
    backbone: str = "mobilenet_v2"
    width_mult: float = 1.0
    affine_rotate_deg: float = 30.0
    perspective_scale: float = 0.2
    prune_amount: float = 0.0
    quantize_export: bool = False
    device: str = "cuda"

    # Accuracy-focused extras (off by default to preserve baseline behavior)
    strong_aug: bool = False
    random_erasing_p: float = 0.0
    use_weighted_sampler: bool = False
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    mix_prob: float = 1.0
    tta_flip: bool = False
    eval_interval: int = 1
    tta_val: bool = False

    # FER2013 class names (order matches integer labels in CSV)
    class_names: List[str] = field(
        default_factory=lambda: [
            "angry",
            "disgust",
            "fear",
            "happy",
            "sad",
            "surprise",
            "neutral",
        ]
    )
