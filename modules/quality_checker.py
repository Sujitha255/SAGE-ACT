"""
modules/quality_checker.py
==========================
Synthetic Data Quality Control module for SAGE-ACT.

Combines:
  1. Image readability & dimension validation (from preprocessing.py)
  2. Blur detection via Laplacian variance (configurable threshold)
  3. Near-duplicate detection via dHash (configurable Hamming threshold)
  4. Dataset balance analysis
  5. Optional CLIP-based action-label similarity scoring

STUDENT EXPLANATION:
  Generative AI models (like Stable Diffusion) sometimes produce
  blurry images, near-identical outputs, or images that don't actually
  match the requested action (e.g. a standing person when you asked
  for "jumping").

  This module acts as a "quality gate" before training:
    • Technical checks (readability, size, blur, duplicates) are fast
      and always available via OpenCV and Pillow.
    • Semantic check (CLIP similarity) is OPTIONAL. CLIP is a vision-
      language model that scores how well an image matches text like
      "A person walking." vs "A person sitting.".

  IMPORTANT LIMITATIONS:
    - Blur scores and CLIP similarity are APPROXIMATE indicators,
      not guaranteed measures of realism or correctness.
    - If CLIP is unavailable (e.g., not installed, offline, or low RAM),
      all other quality checks and the rest of SAGE-ACT keep working.
"""

import logging
import shutil
from pathlib import Path
from typing import Optional

from PIL import Image

from config.settings import (
    ACTION_CLASSES,
    SYNTHETIC_DIR,
    PROCESSED_DIR,
    REJECTED_DIR,
    BLUR_THRESHOLD,
    DUPLICATE_HASH_THRESHOLD,
)
from modules.dataset_manager import list_images, count_images, class_balance_report
from modules.preprocessing import (
    validate_image,
    compute_blur_score,
    compute_dhash,
    get_duplicate_ids,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# CLIP ACTION TEXT PROMPTS
# ─────────────────────────────────────────────────────────────

CLIP_ACTION_PROMPTS = {
    "walking": "A person walking.",
    "running": "A person running.",
    "jumping": "A person jumping.",
    "waving":  "A person waving.",
    "sitting": "A person sitting.",
}

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


# ─────────────────────────────────────────────────────────────
# OPTIONAL CLIP SCORER
# ─────────────────────────────────────────────────────────────

class CLIPScorer:
    """
    Optional CLIP-based image-to-action similarity scorer.

    Loads Hugging Face `CLIPModel` and `CLIPProcessor` lazily.
    If loading or inference fails for any reason, it fails gracefully
    without crashing the application.
    """

    def __init__(self, model_id: str = DEFAULT_CLIP_MODEL):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.device = "cpu"
        self.load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def load(self) -> bool:
        """
        Attempt to load CLIP model and processor.
        Returns True if loaded successfully, False otherwise.
        """
        if self.is_loaded:
            return True

        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = CLIPProcessor.from_pretrained(self.model_id)
            self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
            self.model.eval()
            self.load_error = None
            return True
        except Exception as e:
            self.load_error = str(e)
            logger.warning(f"CLIP could not be loaded (optional feature): {e}")
            self.model = None
            self.processor = None
            return False

    def score_image(
        self,
        image_path: Path,
        expected_action: Optional[str] = None,
    ) -> dict:
        """
        Score an image against all 5 action prompts using CLIP.

        Returns
        -------
        {
          "available":        bool,
          "error":            str,
          "scores":           {action: float (0..1 probability)},
          "top_action":       str | None,
          "expected_score":   float | None,
          "matches_expected": bool | None,
        }
        """
        if not self.is_loaded and not self.load():
            return {
                "available": False,
                "error": self.load_error or "CLIP model not loaded.",
                "scores": {},
                "top_action": None,
                "expected_score": None,
                "matches_expected": None,
            }

        try:
            import torch

            prompts = [CLIP_ACTION_PROMPTS[cls] for cls in ACTION_CLASSES]
            with Image.open(image_path) as img:
                rgb_img = img.convert("RGB")
                inputs = self.processor(
                    text=prompts,
                    images=rgb_img,
                    return_tensors="pt",
                    padding=True,
                )

            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1).squeeze(0).tolist()

            scores = {
                cls: round(float(prob), 4)
                for cls, prob in zip(ACTION_CLASSES, probs)
            }
            top_action = max(scores, key=scores.get)
            expected_score = scores.get(expected_action) if expected_action else None
            matches = (top_action == expected_action) if expected_action else None

            return {
                "available": True,
                "error": "",
                "scores": scores,
                "top_action": top_action,
                "expected_score": expected_score,
                "matches_expected": matches,
            }
        except Exception as e:
            logger.warning(f"CLIP scoring failed for {image_path}: {e}")
            return {
                "available": False,
                "error": str(e),
                "scores": {},
                "top_action": None,
                "expected_score": None,
                "matches_expected": None,
            }


_clip_scorer_instance: Optional[CLIPScorer] = None


def get_clip_scorer(model_id: str = DEFAULT_CLIP_MODEL) -> CLIPScorer:
    """Return a shared CLIPScorer instance."""
    global _clip_scorer_instance
    if _clip_scorer_instance is None or _clip_scorer_instance.model_id != model_id:
        _clip_scorer_instance = CLIPScorer(model_id=model_id)
    return _clip_scorer_instance


# ─────────────────────────────────────────────────────────────
# SINGLE IMAGE & DATASET QUALITY ANALYSIS
# ─────────────────────────────────────────────────────────────

def analyze_image(
    image_path: Path,
    action_label: Optional[str] = None,
    blur_threshold: float = BLUR_THRESHOLD,
    clip_scorer: Optional[CLIPScorer] = None,
    use_clip: bool = False,
) -> dict:
    """
    Run quality checks on a single image.

    Does NOT move files — only inspects and returns a structured dict.
    """
    validation = validate_image(image_path)
    if not validation["valid"]:
        return {
            "path": str(image_path),
            "filename": image_path.name,
            "action_class": action_label or image_path.parent.name,
            "valid": False,
            "reason": validation["reason"],
            "width": 0,
            "height": 0,
            "blur_score": -1.0,
            "is_blurry": True,
            "dhash": None,
            "is_duplicate": False,
            "clip_score": None,
            "clip_top_action": None,
            "status": "rejected_invalid",
        }

    blur_score = compute_blur_score(image_path)
    is_blurry = blur_score < blur_threshold if blur_score >= 0 else True
    dhash = compute_dhash(image_path)

    clip_score = None
    clip_top_action = None
    if use_clip and clip_scorer is not None:
        clip_res = clip_scorer.score_image(image_path, expected_action=action_label)
        if clip_res["available"]:
            clip_score = clip_res["expected_score"]
            clip_top_action = clip_res["top_action"]

    status = "rejected_blurry" if is_blurry else "accepted"

    return {
        "path": str(image_path),
        "filename": image_path.name,
        "action_class": action_label or image_path.parent.name,
        "valid": True,
        "reason": "" if not is_blurry else f"Blur score {blur_score:.1f} < {blur_threshold}",
        "width": validation["width"],
        "height": validation["height"],
        "blur_score": round(blur_score, 2),
        "is_blurry": is_blurry,
        "dhash": dhash,
        "is_duplicate": False,
        "clip_score": clip_score,
        "clip_top_action": clip_top_action,
        "status": status,
    }


def analyze_dataset_quality(
    split: str = "synthetic",
    action: Optional[str] = None,
    blur_threshold: float = BLUR_THRESHOLD,
    duplicate_threshold: int = DUPLICATE_HASH_THRESHOLD,
    use_clip: bool = False,
    clip_scorer: Optional[CLIPScorer] = None,
    progress_callback=None,
) -> dict:
    """
    Analyze image quality across a split (and optional class filter).

    Returns
    -------
    {
      "split":          str,
      "total":          int,
      "accepted_count": int,
      "invalid_count":  int,
      "blurry_count":   int,
      "duplicate_count":int,
      "balance":        dict[str, float],
      "counts_per_class": dict[str, int],
      "clip_enabled":   bool,
      "clip_error":     str,
      "records":        list[dict],
    }
    """
    classes = [action] if action else ACTION_CLASSES
    image_items: list[tuple[str, Path]] = []
    for cls in classes:
        for p in list_images(split, cls):
            image_items.append((cls, p))

    clip_enabled = False
    clip_error = ""
    if use_clip:
        scorer = clip_scorer or get_clip_scorer()
        if scorer.load():
            clip_enabled = True
        else:
            clip_error = scorer.load_error or "CLIP could not be loaded."
    else:
        scorer = None

    records: list[dict] = []
    valid_paths_for_dupes: list[Path] = []
    total = len(image_items)

    for idx, (cls, img_path) in enumerate(image_items):
        if progress_callback:
            progress_callback(f"Checking [{idx + 1}/{total}] {cls}/{img_path.name}")

        rec = analyze_image(
            img_path,
            action_label=cls,
            blur_threshold=blur_threshold,
            clip_scorer=scorer if clip_enabled else None,
            use_clip=clip_enabled,
        )
        records.append(rec)
        if rec["valid"] and not rec["is_blurry"]:
            valid_paths_for_dupes.append(img_path)

    # Duplicate check among valid, sharp images
    dupe_paths: set[Path] = set()
    if len(valid_paths_for_dupes) > 1:
        dupe_paths = get_duplicate_ids(valid_paths_for_dupes, threshold=duplicate_threshold)

    for rec in records:
        p = Path(rec["path"])
        if p in dupe_paths:
            rec["is_duplicate"] = True
            rec["status"] = "rejected_duplicate"
            rec["reason"] = f"Near-duplicate (dHash distance <= {duplicate_threshold})"

    accepted_count = sum(1 for r in records if r["status"] == "accepted")
    invalid_count  = sum(1 for r in records if r["status"] == "rejected_invalid")
    blurry_count   = sum(1 for r in records if r["status"] == "rejected_blurry")
    dupe_count     = sum(1 for r in records if r["status"] == "rejected_duplicate")

    return {
        "split": split,
        "total": total,
        "accepted_count": accepted_count,
        "invalid_count": invalid_count,
        "blurry_count": blurry_count,
        "duplicate_count": dupe_count,
        "balance": class_balance_report(split) if split in ("synthetic", "real") else {},
        "counts_per_class": {
            cls: count_images(split, cls) for cls in ACTION_CLASSES
        } if split in ("synthetic", "real") else {},
        "clip_enabled": clip_enabled,
        "clip_error": clip_error,
        "records": records,
    }


# ─────────────────────────────────────────────────────────────
# ORGANIZING ACCEPTED & REJECTED SAMPLES
# ─────────────────────────────────────────────────────────────

def apply_quality_decisions(
    records: list[dict],
    move_rejected: bool = True,
    copy_accepted_to_processed: bool = False,
) -> dict:
    """
    Organize images based on quality analysis records:
      - Rejected images are moved to data/rejected/<action_class>/ (if move_rejected=True)
      - Accepted images can optionally be copied to data/processed/<action_class>/

    Returns summary counts: {"moved_rejected": int, "copied_accepted": int}
    """
    moved_rejected = 0
    copied_accepted = 0

    for rec in records:
        src = Path(rec["path"])
        cls = rec.get("action_class", "unknown")
        if not src.exists():
            continue

        if rec["status"].startswith("rejected"):
            if move_rejected:
                dst_dir = REJECTED_DIR
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"{cls}_{src.name}"
                try:
                    shutil.move(str(src), str(dst))
                    moved_rejected += 1
                except Exception as e:
                    logger.error(f"Failed to move rejected file {src}: {e}")
        elif rec["status"] == "accepted" and copy_accepted_to_processed:
            dst_dir = PROCESSED_DIR / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / src.name
            try:
                shutil.copy2(str(src), str(dst))
                copied_accepted += 1
            except Exception as e:
                logger.error(f"Failed to copy accepted file {src}: {e}")

    return {
        "moved_rejected": moved_rejected,
        "copied_accepted": copied_accepted,
    }
