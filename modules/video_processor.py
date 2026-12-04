"""
modules/video_processor.py
==========================
Video processing for SAGE-ACT:
  - Phase 8: Extract sampled frames from uploaded MP4 videos & run
             frame-based action classification + prediction aggregation.
  - Phase 9: Assemble ordered synthetic/real still images into short
             MP4 video clips using OpenCV.

STUDENT EXPLANATION:
  MobileNetV2 is a 2D image classifier — it looks at one frame at a time.
  To classify a video:
    1. We sample 1 frame every `sample_interval` frames.
    2. We classify each sampled frame independently.
    3. We average the class probabilities across all sampled frames
       (mean probability aggregation) to get the overall video prediction.

  LIMITATIONS (Important for Viva / Report):
    • Frame-based classification does NOT model temporal motion across
      frames (unlike 3D CNNs or LSTMs). For example, a single still frame
      of "walking" vs "running" can look similar without motion cues.
    • Similarly, assembling independently generated synthetic frames into
      a video clip does NOT guarantee smooth continuous motion or temporal
      consistency between frames.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image

from config.settings import (
    ACTION_CLASSES,
    VIDEO_FRAME_SAMPLE_INTERVAL,
    SYNTHETIC_VIDEO_FPS,
    VIDEOS_DIR,
)
from modules.classifier import load_checkpoint, predict_image

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# PHASE 8: FRAME EXTRACTION & VIDEO ACTION PREDICTION
# ─────────────────────────────────────────────────────────────

def extract_frames(
    video_path: Union[str, Path],
    interval: int = VIDEO_FRAME_SAMPLE_INTERVAL,
    max_frames: int = 30,
) -> dict:
    """
    Extract sampled frames from a video file using OpenCV.

    Returns
    -------
    {
      "frames":        list[PIL.Image.Image] (RGB),
      "frame_indices": list[int],
      "total_frames":  int,
      "fps":           float,
      "duration_sec":  float,
    }
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (total_frames / fps) if fps > 0 else 0.0

    step = max(1, int(interval))
    frames: list[Image.Image] = []
    frame_indices: list[int] = []
    idx = 0

    try:
        while len(frames) < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
                frame_indices.append(idx)
            idx += 1
    finally:
        cap.release()

    return {
        "frames": frames,
        "frame_indices": frame_indices,
        "total_frames": total_frames if total_frames > 0 else idx,
        "fps": round(fps, 2),
        "duration_sec": round(duration_sec, 2),
    }


def predict_video(
    video_path: Union[str, Path],
    checkpoint_path: Union[str, Path],
    sample_interval: int = VIDEO_FRAME_SAMPLE_INTERVAL,
    max_frames: int = 30,
    device: str = "cpu",
) -> dict:
    """
    Run frame-based action classification on a video and aggregate results.

    Aggregation: averages predicted class probabilities across all sampled
    frames, and also computes majority vote across frame-level top predictions.
    """
    extraction = extract_frames(
        video_path=video_path,
        interval=sample_interval,
        max_frames=max_frames,
    )
    frames = extraction["frames"]
    if not frames:
        raise ValueError("No frames could be extracted from the uploaded video.")

    model, class_names, _ = load_checkpoint(checkpoint_path, device=device)

    frame_predictions: list[dict] = []
    prob_sum = {cls: 0.0 for cls in class_names}
    vote_counts = {cls: 0 for cls in class_names}

    for f_idx, pil_frame in zip(extraction["frame_indices"], frames):
        pred = predict_image(model, pil_frame, class_names=class_names, device=device)
        frame_predictions.append({
            "frame_index": f_idx,
            "pil_image": pil_frame,
            "predicted_class": pred["predicted_class"],
            "confidence": pred["confidence"],
            "probabilities": pred["probabilities"],
        })
        for cls in class_names:
            prob_sum[cls] += pred["probabilities"].get(cls, 0.0)
        vote_counts[pred["predicted_class"]] += 1

    n = len(frame_predictions)
    avg_probs = {cls: round(prob_sum[cls] / n, 4) for cls in class_names}
    overall_class = max(avg_probs, key=avg_probs.get)
    majority_class = max(vote_counts, key=vote_counts.get)

    return {
        "predicted_action": overall_class,
        "confidence": avg_probs[overall_class],
        "majority_vote_action": majority_class,
        "average_probabilities": avg_probs,
        "vote_counts": vote_counts,
        "sampled_frame_count": n,
        "video_fps": extraction["fps"],
        "video_duration_sec": extraction["duration_sec"],
        "frame_predictions": frame_predictions,
    }


# ─────────────────────────────────────────────────────────────
# PHASE 9: SYNTHETIC FRAME SEQUENCE VIDEO ASSEMBLY
# ─────────────────────────────────────────────────────────────

def assemble_video_from_images(
    image_paths: list[Union[str, Path]],
    output_path: Optional[Union[str, Path]] = None,
    fps: float = SYNTHETIC_VIDEO_FPS,
    frame_size: tuple[int, int] = (512, 512),
    repeat_each: int = 1,
) -> Path:
    """
    Assemble an ordered list of image files into an MP4 video using OpenCV.

    Parameters
    ----------
    image_paths : ordered list of image file paths
    output_path : destination .mp4 path (defaults to outputs/videos/...)
    fps         : frames per second (lower fps = longer duration per image)
    frame_size  : (width, height) of the output video
    repeat_each : how many times to write each frame (useful to slow playback)

    Returns
    -------
    Path to the generated .mp4 video file.
    """
    if not image_paths:
        raise ValueError("image_paths must contain at least one image.")

    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = VIDEOS_DIR / f"synthetic_sequence_{ts}.mp4"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = int(frame_size[0]), int(frame_size[1])
    fps = max(0.5, float(fps))
    repeat_each = max(1, int(repeat_each))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open OpenCV VideoWriter for {output_path}")

    written = 0
    try:
        for p in image_paths:
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                logger.warning(f"Skipping unreadable image during video assembly: {p}")
                continue
            resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
            for _ in range(repeat_each):
                writer.write(resized)
                written += 1
    finally:
        writer.release()

    if written == 0:
        raise RuntimeError("No readable images were written to the video.")

    logger.info(f"Assembled {written} frames into {output_path}")
    return output_path
