"""
modules/real_dataset.py
=======================
Real Action Dataset Preparation & Leakage-Free Splitting for SAGE-ACT.

Handles:
  1. Class mapping from public datasets (e.g., UCF101, HMDB51) to SAGE-ACT's
     5 classes: walking, running, jumping, waving, sitting.
  2. Video-level Train / Validation / Test splitting BEFORE frame extraction
     so frames from the same source video NEVER leak across splits.
  3. Frame extraction from real video clips (.mp4, .avi, .mov, .mkv) via OpenCV.
  4. Persistent split manifest (`data/metadata/real_splits.csv`) and a
     leakage verification helper.

NOTE ON LARGE DATASETS:
  SAGE-ACT does NOT automatically download UCF101 (~6.5 GB) or HMDB51 (~2 GB).
  Users download only the small subset of classes they need and run this module
  to organize and split them cleanly.
"""

import csv
import logging
import random
import uuid
from pathlib import Path
from typing import Optional

import cv2

from config.settings import (
    ACTION_CLASSES,
    REAL_DIR,
    METADATA_DIR,
    TEST_SPLIT,
    VALIDATION_SPLIT,
)

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
REAL_SPLITS_FILE = "real_splits.csv"
SPLIT_FIELDNAMES = ["image_id", "action_class", "split", "source_video", "file_path"]

# ─────────────────────────────────────────────────────────────
# PUBLIC DATASET CLASS MAPPINGS
# ─────────────────────────────────────────────────────────────
# Public action datasets often use different folder names or finer-grained
# categories. Below are recommended mappings to SAGE-ACT's 5 classes.

UCF101_CLASS_MAPPING = {
    "WalkingWithDog": "walking",
    "JumpingJack":    "jumping",
    "JumpRope":       "jumping",
    "LongJump":       "jumping",
    "HighJump":       "jumping",
    # Note: UCF101 does not have exact standalone 'running', 'waving', 'sitting'
    # folders, so users can supplement from HMDB51 or custom recorded clips.
}

HMDB51_CLASS_MAPPING = {
    "walk": "walking",
    "run":  "running",
    "jump": "jumping",
    "wave": "waving",
    "sit":  "sitting",
}

DEFAULT_IDENTITY_MAPPING = {cls: cls for cls in ACTION_CLASSES}


def resolve_action_class(folder_name: str, custom_mapping: Optional[dict[str, str]] = None) -> Optional[str]:
    """
    Map a dataset folder name to one of SAGE-ACT's 5 action classes.
    Checks custom_mapping first, then exact match, then HMDB51, then UCF101.
    Returns None if no mapping matches.
    """
    if custom_mapping and folder_name in custom_mapping:
        mapped = custom_mapping[folder_name].lower()
        return mapped if mapped in ACTION_CLASSES else None

    lower = folder_name.strip().lower()
    if lower in ACTION_CLASSES:
        return lower
    if lower in HMDB51_CLASS_MAPPING:
        return HMDB51_CLASS_MAPPING[lower]
    if folder_name in UCF101_CLASS_MAPPING:
        return UCF101_CLASS_MAPPING[folder_name]
    return None


# ─────────────────────────────────────────────────────────────
# LEAKAGE-FREE VIDEO SPLITTING
# ─────────────────────────────────────────────────────────────

def split_videos_no_leakage(
    videos_by_class: dict[str, list[Path]],
    val_ratio: float = VALIDATION_SPLIT,
    test_ratio: float = TEST_SPLIT,
    seed: int = 42,
) -> dict[str, dict[str, list[Path]]]:
    """
    Split video files per class into train / val / test WITHOUT data leakage.

    All frames extracted from a given video will belong to the same split.
    Ensures at least 1 video in train when >= 1 video exists, and tries to
    assign at least 1 video to test/val when >= 3 videos exist for a class.

    Returns
    -------
    {
      "train": {cls: [Path, ...]},
      "val":   {cls: [Path, ...]},
      "test":  {cls: [Path, ...]},
    }
    """
    rng = random.Random(seed)
    splits = {
        "train": {cls: [] for cls in ACTION_CLASSES},
        "val":   {cls: [] for cls in ACTION_CLASSES},
        "test":  {cls: [] for cls in ACTION_CLASSES},
    }

    for cls, vids in videos_by_class.items():
        if cls not in ACTION_CLASSES or not vids:
            continue
        vids_copy = list(vids)
        rng.shuffle(vids_copy)
        n = len(vids_copy)

        if n == 1:
            splits["train"][cls].extend(vids_copy)
        elif n == 2:
            splits["train"][cls].append(vids_copy[0])
            splits["test"][cls].append(vids_copy[1])
        else:
            n_test = max(1, round(n * test_ratio))
            n_val  = max(1, round(n * val_ratio))
            # Ensure at least 1 video stays in train
            if n_test + n_val >= n:
                n_test = 1
                n_val = 1
            splits["test"][cls].extend(vids_copy[:n_test])
            splits["val"][cls].extend(vids_copy[n_test:n_test + n_val])
            splits["train"][cls].extend(vids_copy[n_test + n_val:])

    return splits


# ─────────────────────────────────────────────────────────────
# FRAME EXTRACTION & MANIFEST
# ─────────────────────────────────────────────────────────────

def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    source_video_id: str,
    frame_interval: int = 10,
    max_frames: int = 20,
) -> list[Path]:
    """
    Extract frames from a single video file using OpenCV.

    Parameters
    ----------
    video_path      : path to video file
    output_dir      : directory where extracted JPGs are saved
    source_video_id : unique video identifier prefixed to frame filenames
    frame_interval  : extract 1 frame every `frame_interval` frames
    max_frames      : cap on frames extracted per video

    Returns
    -------
    List of saved image Paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning(f"Could not open video: {video_path}")
        return []

    saved_paths: list[Path] = []
    frame_idx = 0
    extracted = 0

    try:
        while extracted < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % max(1, frame_interval) == 0:
                out_name = f"{source_video_id}_f{frame_idx:05d}.jpg"
                out_path = output_dir / out_name
                if cv2.imwrite(str(out_path), frame):
                    saved_paths.append(out_path)
                    extracted += 1
            frame_idx += 1
    finally:
        cap.release()

    return saved_paths


def prepare_real_dataset_from_videos(
    raw_videos_dir: Path,
    custom_mapping: Optional[dict[str, str]] = None,
    frame_interval: int = 10,
    max_frames_per_video: int = 15,
    val_ratio: float = VALIDATION_SPLIT,
    test_ratio: float = TEST_SPLIT,
    seed: int = 42,
    progress_callback=None,
) -> dict:
    """
    Scan `raw_videos_dir/<class_folder>/*.mp4|avi...`, map classes,
    split videos into train/val/test without leakage, extract frames
    into `data/real/<action_class>/`, and write `data/metadata/real_splits.csv`.

    Returns summary dict with counts per split and leakage check status.
    """
    if not raw_videos_dir.exists():
        raise FileNotFoundError(f"Directory not found: {raw_videos_dir}")

    videos_by_class: dict[str, list[Path]] = {cls: [] for cls in ACTION_CLASSES}
    unmapped_folders: list[str] = []

    for sub in sorted(raw_videos_dir.iterdir()):
        if not sub.is_dir():
            continue
        mapped_cls = resolve_action_class(sub.name, custom_mapping=custom_mapping)
        if mapped_cls is None:
            unmapped_folders.append(sub.name)
            continue
        vids = sorted(
            p for p in sub.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        videos_by_class[mapped_cls].extend(vids)

    video_splits = split_videos_no_leakage(
        videos_by_class,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    records: list[dict] = []
    counts = {"train": 0, "val": 0, "test": 0}

    for split_name in ("train", "val", "test"):
        for cls in ACTION_CLASSES:
            out_dir = REAL_DIR / cls
            for vid_path in video_splits[split_name][cls]:
                source_vid_id = f"{vid_path.stem}_{uuid.uuid4().hex[:6]}"
                if progress_callback:
                    progress_callback(f"[{split_name}] Extracting {cls}/{vid_path.name}")
                frames = extract_frames_from_video(
                    vid_path,
                    output_dir=out_dir,
                    source_video_id=source_vid_id,
                    frame_interval=frame_interval,
                    max_frames=max_frames_per_video,
                )
                for fpath in frames:
                    records.append({
                        "image_id":     uuid.uuid4().hex[:12],
                        "action_class": cls,
                        "split":        split_name,
                        "source_video": source_vid_id,
                        "file_path":    str(fpath),
                    })
                    counts[split_name] += 1

    save_real_splits(records)
    leakage_ok, overlap = verify_no_data_leakage(records)

    return {
        "counts": counts,
        "total_frames": sum(counts.values()),
        "unmapped_folders": unmapped_folders,
        "leakage_free": leakage_ok,
        "overlapping_videos": list(overlap),
    }


def save_real_splits(records: list[dict]) -> Path:
    """Write real dataset split records to data/metadata/real_splits.csv."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = METADATA_DIR / REAL_SPLITS_FILE
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)
    return csv_path


def load_real_splits() -> list[dict]:
    """Load real dataset split records from data/metadata/real_splits.csv."""
    csv_path = METADATA_DIR / REAL_SPLITS_FILE
    if not csv_path.exists():
        return []
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_no_data_leakage(records: list[dict]) -> tuple[bool, set[str]]:
    """
    Verify that no `source_video` appears in more than one split
    (train, val, test).

    Returns (is_leakage_free, set_of_overlapping_video_ids).
    """
    by_split = {"train": set(), "val": set(), "test": set()}
    for r in records:
        sp = r.get("split")
        vid = r.get("source_video")
        if sp in by_split and vid:
            by_split[sp].add(vid)

    overlap = (
        (by_split["train"] & by_split["val"])
        | (by_split["train"] & by_split["test"])
        | (by_split["val"] & by_split["test"])
    )
    return (len(overlap) == 0, overlap)

