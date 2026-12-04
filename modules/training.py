"""
modules/training.py
===================
Action Recognition Training Pipeline for SAGE-ACT.

Supports three dataset configurations:
  - "real"      (Experiment A: Real data only)
  - "synthetic" (Experiment B: Synthetic data only)
  - "hybrid"    (Experiment C: Real + Synthetic data)

STUDENT EXPLANATION:
  1. We collect (image_path, label_index) pairs for training & validation.
     If `data/metadata/real_splits.csv` exists, we strictly use its `train`
     and `val` rows for real data so the `test` set is never touched.
  2. Each epoch iterates over mini-batches of images, computes the
     CrossEntropyLoss, and updates MobileNetV2's weights via Adam.
  3. After every epoch, we evaluate on the validation set and save the
     checkpoint with the best validation accuracy.
"""

import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from config.settings import (
    ACTION_CLASSES,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    CHECKPOINTS_DIR,
    DEFAULT_EPOCHS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LR,
    DEFAULT_LR_STEP,
    DEFAULT_LR_GAMMA,
    VALIDATION_SPLIT,
)
from modules.dataset_manager import list_images
from modules.real_dataset import load_real_splits
from modules.classifier import build_model, save_checkpoint

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# PYTORCH DATASET
# ─────────────────────────────────────────────────────────────

class ActionImageDataset(Dataset):
    """
    PyTorch Dataset for loading (image_path, class_index) samples.
    Applies lightweight data augmentation (random horizontal flip) when
    `augment=True`.
    """

    def __init__(self, samples: list[tuple[Path, int]], augment: bool = False):
        self.samples = samples
        self.augment = augment
        self.mean = np.asarray(NORMALIZE_MEAN, dtype=np.float32)
        self.std = np.asarray(NORMALIZE_STD, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB").resize((IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.LANCZOS)
            if self.augment and random.random() < 0.5:
                rgb = rgb.transpose(Image.FLIP_LEFT_RIGHT)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0

        norm = (arr - self.mean) / self.std
        tensor = torch.from_numpy(norm.transpose(2, 0, 1))
        return tensor, label


# ─────────────────────────────────────────────────────────────
# DATA PREPARATION
# ─────────────────────────────────────────────────────────────

def _get_real_train_val_samples(
    class_to_idx: dict[str, int],
    val_split: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """
    Load real train and val samples.
    Uses `real_splits.csv` if available (to prevent test leakage).
    Otherwise splits `data/real/<class>/` randomly.
    """
    split_records = load_real_splits()
    if split_records:
        train_samples: list[tuple[Path, int]] = []
        val_samples: list[tuple[Path, int]] = []
        for rec in split_records:
            sp = rec.get("split")
            cls = rec.get("action_class")
            fpath = Path(rec.get("file_path", ""))
            if cls not in class_to_idx or not fpath.exists():
                continue
            if sp == "train":
                train_samples.append((fpath, class_to_idx[cls]))
            elif sp == "val":
                val_samples.append((fpath, class_to_idx[cls]))
        return train_samples, val_samples

    # Fallback: split data/real/<class>/ directly
    return _split_folder_samples("real", class_to_idx, val_split, seed)


def _split_folder_samples(
    split_name: str,
    class_to_idx: dict[str, int],
    val_split: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split images from `split_name` into train and val per class."""
    rng = random.Random(seed)
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    for cls, idx in class_to_idx.items():
        paths = list(list_images(split_name, cls))
        rng.shuffle(paths)
        if len(paths) <= 1:
            train_samples.extend((p, idx) for p in paths)
            continue
        n_val = max(1, round(len(paths) * val_split))
        if n_val >= len(paths):
            n_val = 1
        val_samples.extend((p, idx) for p in paths[:n_val])
        train_samples.extend((p, idx) for p in paths[n_val:])

    return train_samples, val_samples


def prepare_training_datasets(
    dataset_mode: str,
    val_split: float = VALIDATION_SPLIT,
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[str]]:
    """
    Prepare (train_samples, val_samples, class_names) for one of:
      - "real"
      - "synthetic"
      - "hybrid"
    """
    mode = dataset_mode.lower().strip()
    if mode not in ("real", "synthetic", "hybrid"):
        raise ValueError(
            f"Unknown dataset_mode '{dataset_mode}'. Choose 'real', 'synthetic', or 'hybrid'."
        )

    class_names = list(ACTION_CLASSES)
    class_to_idx = {cls: i for i, cls in enumerate(class_names)}

    if mode == "real":
        train_samples, val_samples = _get_real_train_val_samples(class_to_idx, val_split, seed)
    elif mode == "synthetic":
        train_samples, val_samples = _split_folder_samples("synthetic", class_to_idx, val_split, seed)
    else:  # hybrid
        r_train, r_val = _get_real_train_val_samples(class_to_idx, val_split, seed)
        s_train, s_val = _split_folder_samples("synthetic", class_to_idx, val_split, seed)
        train_samples = r_train + s_train
        val_samples = r_val + s_val

    return train_samples, val_samples, class_names


# ─────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def train_model(
    dataset_mode: str = "synthetic",
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LR,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    checkpoint_name: Optional[str] = None,
    val_split: float = VALIDATION_SPLIT,
    seed: int = 42,
    progress_callback=None,
) -> dict:
    """
    Train a MobileNetV2 action classifier and save the best checkpoint.

    Parameters
    ----------
    dataset_mode      : "real" | "synthetic" | "hybrid"
    epochs            : number of training epochs
    batch_size        : mini-batch size
    learning_rate     : Adam optimizer learning rate
    pretrained        : use ImageNet pretrained MobileNetV2 weights
    freeze_backbone   : freeze convolutional backbone layers
    checkpoint_name   : output filename (without or with .pth)
    progress_callback : optional callable(epoch_info: dict)

    Returns
    -------
    Dictionary containing checkpoint_path, history, best_val_acc, counts, etc.
    """
    torch.manual_seed(seed)
    random.seed(seed)

    train_samples, val_samples, class_names = prepare_training_datasets(
        dataset_mode=dataset_mode,
        val_split=val_split,
        seed=seed,
    )

    if len(train_samples) == 0:
        raise ValueError(
            f"No training images found for dataset mode '{dataset_mode}'. "
            "Generate synthetic images or add real images first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = ActionImageDataset(train_samples, augment=True)
    val_ds = ActionImageDataset(val_samples, augment=False) if val_samples else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0) if val_ds else None

    model = build_model(
        num_classes=len(class_names),
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=DEFAULT_LR_STEP, gamma=DEFAULT_LR_GAMMA
    )

    if not checkpoint_name:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_name = f"mobilenetv2_{dataset_mode}_{ts}.pth"
    if not checkpoint_name.endswith(".pth"):
        checkpoint_name += ".pth"
    checkpoint_path = CHECKPOINTS_DIR / checkpoint_name

    history = {
        "train_loss": [],
        "train_acc":  [],
        "val_loss":   [],
        "val_acc":    [],
    }

    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        # ── Train phase ──
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        # ── Validation phase ──
        val_loss = 0.0
        val_acc = 0.0
        if val_loader is not None and len(val_ds) > 0:
            model.eval()
            v_loss = 0.0
            v_correct = 0
            v_total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    v_loss += loss.item() * inputs.size(0)
                    preds = outputs.argmax(dim=1)
                    v_correct += (preds == labels).sum().item()
                    v_total += labels.size(0)
            val_loss = v_loss / max(1, v_total)
            val_acc = v_correct / max(1, v_total)
        else:
            val_loss = train_loss
            val_acc = train_acc

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        # Save best checkpoint
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model,
                class_names=class_names,
                save_path=checkpoint_path,
                metadata={
                    "dataset_mode": dataset_mode,
                    "epochs": epochs,
                    "best_epoch": epoch,
                    "best_val_acc": round(best_val_acc, 4),
                    "train_count": len(train_samples),
                    "val_count": len(val_samples),
                    "trained_at": datetime.now().isoformat(),
                },
            )

        if progress_callback:
            progress_callback({
                "epoch": epoch,
                "epochs": epochs,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            })

    return {
        "checkpoint_path": str(checkpoint_path),
        "dataset_mode": dataset_mode,
        "class_names": class_names,
        "epochs": epochs,
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "best_val_acc": round(best_val_acc, 4),
        "history": history,
        "device": device,
    }
