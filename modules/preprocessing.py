"""
modules/preprocessing.py
========================
Image preprocessing pipeline for SAGE-ACT.

Provides:
  - Image validation (can it be opened?)
  - Blur detection using Laplacian variance (OpenCV)
  - Near-duplicate detection using difference hash (dHash)
  - Resizing and normalisation for model input
  - Batch preprocessing with accept / reject logic
  - Quality score report per image

STUDENT EXPLANATION:
  Before training, every image must be:
    1. VALIDATED  — confirm the file is a readable image, not corrupted.
    2. FILTERED   — remove blurry or near-duplicate images that add noise.
    3. RESIZED    — all images must be the same size for the model (224×224).
    4. NORMALISED — pixel values scaled so the model trains stably.

  We use two OpenCV-based techniques:
    • Laplacian variance  → measures sharpness (blurry = low variance)
    • dHash (difference hash) → compact fingerprint for duplicate detection

  These are APPROXIMATE quality signals, not guarantees.
  A sharp image can still be unrealistic; a blurry image can still
  represent a valid action. Always review rejected images manually.
"""

import logging
import hashlib
from pathlib import Path
from typing import Optional
import shutil

import numpy as np
import cv2
from PIL import Image

from config.settings import (
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    BLUR_THRESHOLD,
    MIN_IMAGE_DIM,
    MAX_IMAGE_DIM,
    DUPLICATE_HASH_THRESHOLD,
    REJECTED_DIR,
    PROCESSED_DIR,
    ACTION_CLASSES,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# 1. IMAGE VALIDATION
# ─────────────────────────────────────────────────────────────

def validate_image(image_path: Path) -> dict:
    """
    Check whether an image file is readable and within dimension limits.

    Returns
    -------
    {
      "valid":   bool,
      "reason":  str  (empty string if valid),
      "width":   int,
      "height":  int,
    }
    """
    result = {"valid": False, "reason": "", "width": 0, "height": 0}

    if not image_path.exists():
        result["reason"] = "File does not exist."
        return result

    if image_path.stat().st_size == 0:
        result["reason"] = "File is empty (0 bytes)."
        return result

    try:
        with Image.open(image_path) as img:
            img.verify()          # catches truncated / corrupt files
    except Exception as e:
        result["reason"] = f"Corrupt or unreadable file: {e}"
        return result

    # Re-open after verify (verify() closes the file handle)
    try:
        with Image.open(image_path) as img:
            w, h = img.size
    except Exception as e:
        result["reason"] = f"Cannot read image dimensions: {e}"
        return result

    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        result["reason"] = (
            f"Image too small: {w}×{h}. "
            f"Minimum is {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM}."
        )
        return result

    if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
        result["reason"] = (
            f"Image too large: {w}×{h}. "
            f"Maximum is {MAX_IMAGE_DIM}×{MAX_IMAGE_DIM}."
        )
        return result

    result.update({"valid": True, "width": w, "height": h})
    return result


# ─────────────────────────────────────────────────────────────
# 2. BLUR DETECTION
# ─────────────────────────────────────────────────────────────

def compute_blur_score(image_path: Path) -> float:
    """
    Compute the Laplacian variance of an image.

    How it works
    ------------
    The Laplacian operator detects edges. A sharp image has many
    strong edges → high variance. A blurry image has soft edges →
    low variance.

    Returns
    -------
    float — variance of the Laplacian. Higher = sharper.
    Returns -1.0 if the image cannot be read.

    Threshold (from config): images below BLUR_THRESHOLD are flagged.
    Default threshold = 100.0  (adjust in config/settings.py)

    LIMITATION: This threshold is a heuristic. A correctly-blurred
    motion shot will be flagged. Plain-background synthetic images
    can score low even if they look fine. Always review rejects.
    """
    try:
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            return -1.0
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())
    except Exception as e:
        logger.warning(f"Blur detection failed for {image_path}: {e}")
        return -1.0


def is_blurry(image_path: Path, threshold: float = BLUR_THRESHOLD) -> bool:
    """Return True if the image's blur score is below the threshold."""
    score = compute_blur_score(image_path)
    if score < 0:
        return True      # unreadable → treat as blurry
    return score < threshold


# ─────────────────────────────────────────────────────────────
# 3. DUPLICATE DETECTION (dHash)
# ─────────────────────────────────────────────────────────────

def compute_dhash(image_path: Path, hash_size: int = 8) -> Optional[str]:
    """
    Compute a difference hash (dHash) for an image.

    How it works
    ------------
    1. Resize the image to (hash_size+1) × hash_size pixels.
    2. Convert to grayscale.
    3. For each row, compare adjacent pixel pairs:
       bit = 1 if left > right, else 0.
    4. Encode all bits as a hex string.

    Two images with a Hamming distance ≤ DUPLICATE_HASH_THRESHOLD
    are considered near-duplicates.

    Returns
    -------
    Hex string hash, or None if the image cannot be read.
    """
    try:
        with Image.open(image_path) as img:
            img_gray = img.convert("L").resize(
                (hash_size + 1, hash_size), Image.LANCZOS
            )
        pixels = np.array(img_gray, dtype=np.int32)
        # Compare adjacent columns: 1 if left pixel > right pixel
        diff = pixels[:, :-1] > pixels[:, 1:]
        bits = diff.flatten()
        # Pack bits into an integer then convert to hex
        hash_int = 0
        for bit in bits:
            hash_int = (hash_int << 1) | int(bit)
        total_bits = hash_size * hash_size
        hex_str = format(hash_int, f"0{total_bits // 4}x")
        return hex_str
    except Exception as e:
        logger.warning(f"dHash failed for {image_path}: {e}")
        return None


def _hamming_distance(hash1: str, hash2: str) -> int:
    """Compute bitwise Hamming distance between two hex hash strings."""
    if len(hash1) != len(hash2):
        return int(1e9)   # incompatible hashes
    n1 = int(hash1, 16)
    n2 = int(hash2, 16)
    xor = n1 ^ n2
    return bin(xor).count("1")


def find_duplicates(
    image_paths: list[Path],
    threshold: int = DUPLICATE_HASH_THRESHOLD,
) -> list[tuple[Path, Path, int]]:
    """
    Find near-duplicate pairs in a list of image paths.

    Parameters
    ----------
    image_paths : list of image Paths to compare
    threshold   : max Hamming distance to call two images duplicates

    Returns
    -------
    List of (path_a, path_b, distance) tuples where the pair is a duplicate.
    """
    # Compute hashes for all images
    hashes: list[tuple[Path, str]] = []
    for p in image_paths:
        h = compute_dhash(p)
        if h:
            hashes.append((p, h))

    duplicates = []
    n = len(hashes)
    for i in range(n):
        for j in range(i + 1, n):
            dist = _hamming_distance(hashes[i][1], hashes[j][1])
            if dist <= threshold:
                duplicates.append((hashes[i][0], hashes[j][0], dist))

    return duplicates


def get_duplicate_ids(
    image_paths: list[Path],
    threshold: int = DUPLICATE_HASH_THRESHOLD,
) -> set[Path]:
    """
    Return the set of Path objects that are duplicates (the SECOND of each pair).
    The first occurrence is kept; all subsequent near-matches are flagged.
    """
    # Compute all hashes
    hashes: list[tuple[Path, str]] = []
    for p in image_paths:
        h = compute_dhash(p)
        if h:
            hashes.append((p, h))

    seen_hashes: list[tuple[Path, str]] = []
    to_remove: set[Path] = set()

    for path, h in hashes:
        is_dup = False
        for _, seen_h in seen_hashes:
            if _hamming_distance(h, seen_h) <= threshold:
                is_dup = True
                break
        if is_dup:
            to_remove.add(path)
        else:
            seen_hashes.append((path, h))

    return to_remove


# ─────────────────────────────────────────────────────────────
# 4. RESIZE AND NORMALISE (for model input)
# ─────────────────────────────────────────────────────────────

def resize_image(pil_image: Image.Image, size: tuple = IMAGE_SIZE) -> Image.Image:
    """
    Resize a PIL image to (width, height) = size using LANCZOS resampling.
    Converts to RGB to ensure 3 channels (handles RGBA, L, etc.).
    """
    return pil_image.convert("RGB").resize((size[1], size[0]), Image.LANCZOS)


def normalize_array(arr: np.ndarray) -> np.ndarray:
    """
    Apply ImageNet normalisation to a float32 numpy array of shape (H, W, 3).
    Pixel values should already be in [0, 1] before calling this.

    Formula: normalized = (value - mean) / std
    """
    mean = np.array(NORMALIZE_MEAN, dtype=np.float32)
    std  = np.array(NORMALIZE_STD,  dtype=np.float32)
    return (arr - mean) / std


def preprocess_for_model(image_path: Path) -> Optional[np.ndarray]:
    """
    Load an image, resize it to IMAGE_SIZE, and normalise it.

    Returns
    -------
    np.ndarray of shape (H, W, 3) with float32 values, normalised.
    Returns None if the image cannot be read.

    This is used at inference time (prediction page).
    For training, we use torchvision transforms instead (see training.py).
    """
    try:
        with Image.open(image_path) as img:
            img_resized = resize_image(img)
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        return normalize_array(arr)
    except Exception as e:
        logger.error(f"preprocess_for_model failed for {image_path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# 5. PER-IMAGE QUALITY REPORT
# ─────────────────────────────────────────────────────────────

def image_quality_report(image_path: Path) -> dict:
    """
    Run all checks on a single image and return a consolidated report.

    Returns
    -------
    {
      "path":        str,
      "valid":       bool,
      "reason":      str,     # why it's invalid (empty if valid)
      "width":       int,
      "height":      int,
      "blur_score":  float,   # Laplacian variance (-1 if unreadable)
      "is_blurry":   bool,
      "dhash":       str | None,
      "accepted":    bool,    # True if valid AND not blurry
    }
    """
    path_str = str(image_path)

    validation = validate_image(image_path)
    if not validation["valid"]:
        return {
            "path":       path_str,
            "valid":      False,
            "reason":     validation["reason"],
            "width":      0,
            "height":     0,
            "blur_score": -1.0,
            "is_blurry":  True,
            "dhash":      None,
            "accepted":   False,
        }

    blur_score = compute_blur_score(image_path)
    blurry     = blur_score < BLUR_THRESHOLD if blur_score >= 0 else True
    dhash      = compute_dhash(image_path)

    return {
        "path":       path_str,
        "valid":      True,
        "reason":     "",
        "width":      validation["width"],
        "height":     validation["height"],
        "blur_score": round(blur_score, 2),
        "is_blurry":  blurry,
        "dhash":      dhash,
        "accepted":   not blurry,
    }


# ─────────────────────────────────────────────────────────────
# 6. BATCH PREPROCESSING
# ─────────────────────────────────────────────────────────────

def preprocess_batch(
    image_paths: list[Path],
    move_rejected: bool = True,
    remove_duplicates: bool = True,
    progress_callback=None,
) -> dict:
    """
    Run validation, blur detection, and duplicate removal over a list of images.

    Parameters
    ----------
    image_paths       : images to process
    move_rejected     : if True, move rejected files to data/rejected/
    remove_duplicates : if True, detect and reject near-duplicates
    progress_callback : callable(message: str) for UI updates

    Returns
    -------
    {
      "total":           int,
      "accepted":        [Path, ...],
      "rejected_blurry": [Path, ...],
      "rejected_invalid":[Path, ...],
      "rejected_dupes":  [Path, ...],
      "reports":         [dict, ...]   # one per image
    }
    """
    def _cb(msg):
        if progress_callback:
            progress_callback(msg)

    total      = len(image_paths)
    accepted   = []
    rej_blurry = []
    rej_invalid= []
    reports    = []

    _cb(f"Starting batch preprocessing of {total} images…")

    for i, path in enumerate(image_paths):
        _cb(f"[{i+1}/{total}] Checking: {path.name}")
        report = image_quality_report(path)
        reports.append(report)

        if not report["valid"]:
            rej_invalid.append(path)
            if move_rejected:
                _safe_move(path, REJECTED_DIR / path.name)
        elif report["is_blurry"]:
            rej_blurry.append(path)
            if move_rejected:
                _safe_move(path, REJECTED_DIR / path.name)
        else:
            accepted.append(path)

    # Duplicate detection on accepted images
    rej_dupes = []
    if remove_duplicates and len(accepted) > 1:
        _cb("Running duplicate detection…")
        dupe_set = get_duplicate_ids(accepted)
        for path in list(accepted):
            if path in dupe_set:
                accepted.remove(path)
                rej_dupes.append(path)
                if move_rejected:
                    _safe_move(path, REJECTED_DIR / path.name)

    _cb(
        f"Done. Accepted: {len(accepted)} | "
        f"Blurry: {len(rej_blurry)} | "
        f"Invalid: {len(rej_invalid)} | "
        f"Duplicates: {len(rej_dupes)}"
    )

    return {
        "total":            total,
        "accepted":         accepted,
        "rejected_blurry":  rej_blurry,
        "rejected_invalid": rej_invalid,
        "rejected_dupes":   rej_dupes,
        "reports":          reports,
    }


def _safe_move(src: Path, dst: Path) -> None:
    """Move a file, creating the destination directory if needed."""
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Avoid name collisions in rejected/
        if dst.exists():
            stem   = dst.stem
            suffix = dst.suffix
            dst    = dst.parent / f"{stem}_{src.parent.name}{suffix}"
        shutil.move(str(src), str(dst))
    except Exception as e:
        logger.error(f"Could not move {src} → {dst}: {e}")
