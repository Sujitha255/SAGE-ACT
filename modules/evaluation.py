"""
modules/evaluation.py
=====================
Experimental Comparison & Evaluation for SAGE-ACT (Phase 10).

Evaluates trained models (Experiment A: Real only, Experiment B: Synthetic only,
Experiment C: Real + Synthetic) on the SAME held-out real test dataset.

Computes:
  - Overall Accuracy
  - Macro & Weighted Precision, Recall, F1-score
  - Per-class Precision, Recall, F1-score, Support
  - Confusion Matrix

IMPORTANT:
  This module NEVER fabricates metrics. Only actual completed model
  evaluations on real test samples are recorded and displayed.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from config.settings import (
    ACTION_CLASSES,
    RESULTS_DIR,
    RESULTS_FILE,
    DEFAULT_BATCH_SIZE,
)
from modules.classifier import load_checkpoint
from modules.dataset_manager import list_images
from modules.real_dataset import load_real_splits
from modules.training import ActionImageDataset, train_model

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# HELD-OUT REAL TEST SET LOADER
# ─────────────────────────────────────────────────────────────

def get_held_out_test_samples(
    class_names: list[str] = ACTION_CLASSES,
) -> tuple[list[tuple[Path, int]], str]:
    """
    Retrieve the held-out real test set.

    Prefers `data/metadata/real_splits.csv` (`split == "test"`) so test
    videos are strictly disjoint from training/validation videos.
    Falls back to `data/real/<class>/` if no split manifest exists.

    Returns
    -------
    (samples: list[(Path, label_idx)], source_description: str)
    """
    class_to_idx = {cls: i for i, cls in enumerate(class_names)}
    split_records = load_real_splits()

    if split_records:
        for target_split, desc in (
            ("test", "real_splits.csv (held-out test videos)"),
            ("val", "real_splits.csv (val split — single video per class)"),
            ("train", "real_splits.csv (train split — single video per class)"),
        ):
            samples: list[tuple[Path, int]] = []
            for rec in split_records:
                if rec.get("split") != target_split:
                    continue
                cls = rec.get("action_class")
                fpath = Path(rec.get("file_path", ""))
                if cls in class_to_idx and fpath.exists():
                    samples.append((fpath, class_to_idx[cls]))
            if samples:
                return samples, desc
        return [], "real_splits.csv (no valid test images found)"

    # Fallback: all images in data/real/<class>/
    fallback: list[tuple[Path, int]] = []
    for cls, idx in class_to_idx.items():
        for p in list_images("real", cls):
            fallback.append((p, idx))
    return fallback, "data/real/ (no real_splits.csv manifest found)"


# ─────────────────────────────────────────────────────────────
# MODEL EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate_checkpoint(
    checkpoint_path: Union[str, Path],
    test_samples: Optional[list[tuple[Path, int]]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
) -> dict:
    """
    Evaluate a saved MobileNetV2 checkpoint on `test_samples` (or the
    held-out real test set if `test_samples` is None).
    """
    model, class_names, ckpt_meta = load_checkpoint(checkpoint_path, device=device)

    if test_samples is None:
        test_samples, test_source = get_held_out_test_samples(class_names)
    else:
        test_source = "custom_test_samples"

    if not test_samples:
        raise ValueError(
            "No real test images found to evaluate on. "
            "Add real images or prepare a real dataset first."
        )

    test_ds = ActionImageDataset(test_samples, augment=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    y_true: list[int] = []
    y_pred: list[int] = []

    model.eval()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    labels_idx = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))

    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
    )

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average=None, zero_division=0
    )
    per_class = {}
    for i, cls in enumerate(class_names):
        per_class[cls] = {
            "precision": round(float(p_cls[i]), 4),
            "recall":    round(float(r_cls[i]), 4),
            "f1_score":  round(float(f1_cls[i]), 4),
            "support":   int(sup_cls[i]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx).tolist()

    return {
        "status": "completed",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_name": Path(checkpoint_path).name,
        "dataset_mode": ckpt_meta.get("dataset_mode", "unknown"),
        "class_names": class_names,
        "test_count": len(y_true),
        "test_source": test_source,
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(prec_w), 4),
        "recall_weighted": round(float(rec_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "precision_macro": round(float(prec_m), 4),
        "recall_macro": round(float(rec_m), 4),
        "f1_macro": round(float(f1_m), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "evaluated_at": datetime.now().isoformat(),
    }


# ─────────────────────────────────────────────────────────────
# EXPERIMENT SUITE (A: Real, B: Synthetic, C: Hybrid)
# ─────────────────────────────────────────────────────────────

EXPERIMENT_CONFIGS = {
    "Experiment A (Real Only)":        "real",
    "Experiment B (Synthetic Only)":   "synthetic",
    "Experiment C (Real + Synthetic)": "hybrid",
}


def run_experiment_suite(
    epochs: int = 5,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = 1e-3,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    progress_callback=None,
) -> dict:
    """
    Train and evaluate Experiments A, B, and C on the SAME held-out real test set.
    Saves completed results to outputs/results/experiment_results.json.
    """
    test_samples, test_source = get_held_out_test_samples(ACTION_CLASSES)
    if not test_samples:
        raise ValueError(
            "Cannot run experiment suite: no real test samples found."
        )

    results = {
        "run_at": datetime.now().isoformat(),
        "test_count": len(test_samples),
        "test_source": test_source,
        "experiments": {},
    }

    for exp_label, mode in EXPERIMENT_CONFIGS.items():
        if progress_callback:
            progress_callback(f"Running {exp_label}…")
        try:
            train_res = train_model(
                dataset_mode=mode,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                pretrained=pretrained,
                freeze_backbone=freeze_backbone,
                checkpoint_name=f"exp_{mode}",
            )
            eval_res = evaluate_checkpoint(
                checkpoint_path=train_res["checkpoint_path"],
                test_samples=test_samples,
                batch_size=batch_size,
            )
            eval_res["train_count"] = train_res["train_count"]
            eval_res["val_count"] = train_res["val_count"]
            eval_res["history"] = train_res["history"]
            results["experiments"][exp_label] = eval_res
        except Exception as e:
            logger.warning(f"{exp_label} skipped/failed: {e}")
            results["experiments"][exp_label] = {
                "status": "skipped",
                "dataset_mode": mode,
                "reason": str(e),
            }

    save_experiment_results(results)
    return results


def save_experiment_results(results: dict, path: Optional[Path] = None) -> Path:
    """Persist experiment results JSON to outputs/results/experiment_results.json."""
    out_path = path or (RESULTS_DIR / RESULTS_FILE)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return out_path


def load_experiment_results(path: Optional[Path] = None) -> Optional[dict]:
    """Load saved experiment results JSON if it exists."""
    in_path = path or (RESULTS_DIR / RESULTS_FILE)
    if not in_path.exists():
        return None
    with open(in_path, "r", encoding="utf-8") as f:
        return json.load(f)
