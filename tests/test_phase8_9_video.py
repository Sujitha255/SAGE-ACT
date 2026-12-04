"""
tests/test_phase8_9_video.py
============================
Phase 8 & Phase 9 tests for modules/video_processor.py

Tests cover:
  - Phase 8: Frame extraction from an MP4 video, sampling interval,
             and end-to-end video action prediction using a saved MobileNetV2 checkpoint.
  - Phase 9: Assembling ordered PNG images into an MP4 video clip,
             verifying frame count & readability via OpenCV.

Run with:
    python -m pytest tests/test_phase8_9_video.py -v
"""

import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def _make_test_images(tmp_path: Path, n: int = 4) -> list[Path]:
    paths = []
    for i in range(n):
        p = tmp_path / f"frame_{i:02d}.png"
        arr = np.full((128, 128, 3), (i * 50 % 255, 100, 200), dtype=np.uint8)
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


class TestPhase9VideoAssembly:

    def test_assemble_video_creates_readable_mp4(self, tmp_path):
        from modules.video_processor import assemble_video_from_images

        imgs = _make_test_images(tmp_path, n=4)
        out_vid = tmp_path / "out_seq.mp4"

        saved = assemble_video_from_images(
            image_paths=imgs,
            output_path=out_vid,
            fps=4.0,
            frame_size=(128, 128),
            repeat_each=2,
        )

        assert saved.exists()
        assert saved.stat().st_size > 0

        cap = cv2.VideoCapture(str(saved))
        assert cap.isOpened()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count == 8  # 4 images * repeat_each=2

    def test_assemble_empty_raises(self, tmp_path):
        from modules.video_processor import assemble_video_from_images
        with pytest.raises(ValueError, match="at least one image"):
            assemble_video_from_images([], output_path=tmp_path / "empty.mp4")


class TestPhase8VideoPrediction:

    def test_extract_frames_with_interval(self, tmp_path):
        from modules.video_processor import assemble_video_from_images, extract_frames

        imgs = _make_test_images(tmp_path, n=5)
        vid_path = assemble_video_from_images(
            imgs, output_path=tmp_path / "sample.mp4", fps=5.0, frame_size=(128, 128), repeat_each=2
        )

        res = extract_frames(vid_path, interval=3, max_frames=10)
        assert len(res["frames"]) == 4   # indices 0, 3, 6, 9 out of 10 frames
        assert res["frame_indices"] == [0, 3, 6, 9]

    def test_predict_video_end_to_end(self, tmp_path):
        from modules.classifier import build_model, save_checkpoint
        from modules.video_processor import assemble_video_from_images, predict_video
        from config.settings import ACTION_CLASSES

        # Save a lightweight untrained MobileNetV2 checkpoint for inference test
        model = build_model(num_classes=len(ACTION_CLASSES), pretrained=False, freeze_backbone=True)
        ckpt_path = tmp_path / "test_vid_ckpt.pth"
        save_checkpoint(model, ACTION_CLASSES, ckpt_path)

        imgs = _make_test_images(tmp_path, n=3)
        vid_path = assemble_video_from_images(
            imgs, output_path=tmp_path / "pred_input.mp4", fps=5.0, frame_size=(128, 128), repeat_each=1
        )

        pred = predict_video(
            video_path=vid_path,
            checkpoint_path=ckpt_path,
            sample_interval=1,
            max_frames=10,
            device="cpu",
        )

        assert pred["predicted_action"] in ACTION_CLASSES
        assert pred["majority_vote_action"] in ACTION_CLASSES
        assert pred["sampled_frame_count"] == 3
        assert len(pred["frame_predictions"]) == 3
        assert abs(sum(pred["average_probabilities"].values()) - 1.0) < 1e-2

