"""
modules/dataset_manager.py
==========================
Dataset management — scanning, counting, metadata, deletion, stats,
and zip download for both synthetic and real image collections.

STUDENT EXPLANATION:
  This module is the "librarian" for all images in the project.
  It knows where images live, how many there are per class and split,
  what their metadata says, and how to safely delete or export them.

  It does NOT load images into tensors — that is preprocessing.py's job.
  It works at the file-system and CSV level.
"""

import os
import csv
import json
import shutil
import zipfile
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

from config.settings import (
    ACTION_CLASSES,
    SYNTHETIC_DIR,
    REAL_DIR,
    PROCESSED_DIR,
    REJECTED_DIR,
    METADATA_DIR,
    RESULTS_DIR,
    SYNTHETIC_METADATA_FILE,
    REAL_METADATA_FILE,
)

logger = logging.getLogger(__name__)

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ─────────────────────────────────────────────────────────────
# LOW-LEVEL FILE HELPERS
# ─────────────────────────────────────────────────────────────

def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _list_images_in_dir(directory: Path) -> list[Path]:
    """Return sorted list of image Paths directly inside `directory`."""
    if not directory.exists():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and _is_image(p))


# ─────────────────────────────────────────────────────────────
# IMAGE LISTING — PER CLASS & SPLIT
# ─────────────────────────────────────────────────────────────

def list_images(split: str, action: Optional[str] = None) -> list[Path]:
    """
    Return all image Paths for a given split and optional class filter.

    Parameters
    ----------
    split  : "synthetic" | "real" | "processed" | "rejected"
    action : specific class name, or None for all classes

    Returns
    -------
    Sorted list of Path objects.
    """
    root = {
        "synthetic": SYNTHETIC_DIR,
        "real":      REAL_DIR,
        "processed": PROCESSED_DIR,
        "rejected":  REJECTED_DIR,
    }.get(split)

    if root is None:
        raise ValueError(f"Unknown split '{split}'. Use synthetic/real/processed/rejected.")

    if split in ("processed", "rejected"):
        # Flat directory — no class sub-folders
        return _list_images_in_dir(root)

    if action:
        return _list_images_in_dir(root / action)

    # All classes
    all_images = []
    for cls in ACTION_CLASSES:
        all_images.extend(_list_images_in_dir(root / cls))
    return sorted(all_images)


def list_images_by_class(split: str) -> dict[str, list[Path]]:
    """
    Return {class_name: [Path, ...]} for the given split.
    Only valid for "synthetic" and "real" splits.
    """
    if split not in ("synthetic", "real"):
        raise ValueError("list_images_by_class only supports 'synthetic' and 'real'.")
    return {cls: list_images(split, cls) for cls in ACTION_CLASSES}


# ─────────────────────────────────────────────────────────────
# COUNTING & STATISTICS
# ─────────────────────────────────────────────────────────────

def count_images(split: str, action: Optional[str] = None) -> int:
    """Return the number of images in the given split (and optional class)."""
    return len(list_images(split, action))


def dataset_stats() -> dict:
    """
    Return a summary dictionary of image counts across the whole project.

    Returns
    -------
    {
      "synthetic": {"total": int, "per_class": {cls: int}},
      "real":      {"total": int, "per_class": {cls: int}},
      "processed": int,
      "rejected":  int,
      "total_all": int,
    }
    """
    stats = {}
    for split in ("synthetic", "real"):
        per_class = {cls: count_images(split, cls) for cls in ACTION_CLASSES}
        stats[split] = {
            "total":     sum(per_class.values()),
            "per_class": per_class,
        }
    stats["processed"] = count_images("processed")
    stats["rejected"]  = count_images("rejected")
    stats["total_all"] = (
        stats["synthetic"]["total"]
        + stats["real"]["total"]
        + stats["processed"]
        + stats["rejected"]
    )
    return stats


def class_balance_report(split: str) -> dict[str, float]:
    """
    Return the fraction of images each class contributes to the split.
    Useful for detecting imbalanced datasets.
    """
    per_class = {cls: count_images(split, cls) for cls in ACTION_CLASSES}
    total = sum(per_class.values())
    if total == 0:
        return {cls: 0.0 for cls in ACTION_CLASSES}
    return {cls: round(n / total, 4) for cls, n in per_class.items()}


# ─────────────────────────────────────────────────────────────
# METADATA — REAL IMAGES
# ─────────────────────────────────────────────────────────────
# Real images can be added manually or via the dataset import
# workflow. We track them in a separate CSV.

REAL_METADATA_FIELDNAMES = [
    "image_id", "action_class", "file_path",
    "source", "width", "height", "added_at",
]


def _real_metadata_path() -> Path:
    return METADATA_DIR / REAL_METADATA_FILE


def register_real_image(image_path: Path, action: str, source: str = "manual") -> dict:
    """
    Register a real image in the real metadata CSV.
    Returns the metadata row dict.
    """
    import uuid
    from PIL import Image as PILImage

    if action not in ACTION_CLASSES:
        raise ValueError(f"Unknown action class: {action}")

    # Try to get image dimensions
    try:
        with PILImage.open(image_path) as img:
            w, h = img.size
    except Exception:
        w, h = 0, 0

    row = {
        "image_id":    uuid.uuid4().hex[:12],
        "action_class": action,
        "file_path":   str(image_path),
        "source":      source,
        "width":       w,
        "height":      h,
        "added_at":    datetime.now().isoformat(),
    }

    csv_path = _real_metadata_path()
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REAL_METADATA_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return row


def load_real_metadata() -> list[dict]:
    csv_path = _real_metadata_path()
    if not csv_path.exists():
        return []
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ─────────────────────────────────────────────────────────────
# DELETION
# ─────────────────────────────────────────────────────────────

def delete_image(image_path: Path, remove_metadata: bool = True) -> bool:
    """
    Delete an image file from disk and optionally remove its metadata row.

    Parameters
    ----------
    image_path      : full path to the image file
    remove_metadata : if True, attempt to remove the row from metadata CSVs

    Returns
    -------
    True if the file was deleted, False if it did not exist.
    """
    if not image_path.exists():
        logger.warning(f"delete_image: file not found: {image_path}")
        return False

    image_path.unlink()

    if remove_metadata:
        # Try synthetic metadata
        try:
            from modules.generator import load_metadata_csv, delete_image_from_metadata
            rows = load_metadata_csv()
            for row in rows:
                if row.get("file_path") == str(image_path):
                    delete_image_from_metadata(row["image_id"])
                    break
        except Exception as e:
            logger.debug(f"Could not remove synthetic metadata: {e}")

    return True


def delete_all_images(split: str, action: Optional[str] = None) -> int:
    """
    Delete all images in the given split (and optional class).
    Returns the number of files deleted.
    CAUTION: This is irreversible.
    """
    images = list_images(split, action)
    deleted = 0
    for img in images:
        if delete_image(img, remove_metadata=True):
            deleted += 1
    return deleted


# ─────────────────────────────────────────────────────────────
# EXPORT / DOWNLOAD
# ─────────────────────────────────────────────────────────────

def export_dataset_zip(
    split: str,
    action: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Create a zip archive of the requested images.

    Parameters
    ----------
    split       : "synthetic" | "real" | "all"
    action      : specific class (None = all classes)
    output_path : where to save the zip (default: outputs/results/)

    Returns
    -------
    Path to the created zip file.
    """
    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        label = action or "all_classes"
        output_path = RESULTS_DIR / f"dataset_{split}_{label}_{ts}.zip"

    splits_to_pack = ["synthetic", "real"] if split == "all" else [split]
    images = []
    for s in splits_to_pack:
        images.extend(list_images(s, action))

    if not images:
        raise ValueError("No images found to export.")

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for img_path in images:
            # Preserve relative structure inside the zip
            # e.g. synthetic/walking/img.png
            try:
                rel = img_path.relative_to(img_path.parent.parent.parent)
            except ValueError:
                rel = img_path.name
            zf.write(img_path, arcname=str(rel))

    logger.info(f"Exported {len(images)} images to {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────────
# RECENT ACTIVITY
# ─────────────────────────────────────────────────────────────

def get_recent_activity(n: int = 5) -> list[dict]:
    """
    Return the N most recently generated synthetic images
    (from metadata CSV), newest first.
    """
    try:
        from modules.generator import load_metadata_csv
        rows = load_metadata_csv()
        rows_sorted = sorted(
            rows,
            key=lambda r: r.get("generated_at", ""),
            reverse=True,
        )
        return rows_sorted[:n]
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────
# AVAILABLE TRAINED MODELS
# ─────────────────────────────────────────────────────────────

def list_trained_models() -> list[dict]:
    """
    Return a list of available .pth checkpoint files.
    Each entry: {"name": str, "path": str, "size_mb": float, "modified": str}
    """
    from config.settings import CHECKPOINTS_DIR
    models = []
    for f in sorted(CHECKPOINTS_DIR.glob("*.pth")):
        size_mb = f.stat().st_size / (1024 * 1024)
        modified = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        models.append({
            "name":      f.name,
            "path":      str(f),
            "size_mb":   round(size_mb, 2),
            "modified":  modified,
        })
    return models
