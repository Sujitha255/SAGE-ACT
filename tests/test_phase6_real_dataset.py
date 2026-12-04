"""
tests/test_phase6_real_dataset.py
=================================
Phase 6 tests for modules/real_dataset.py

Creates tiny synthetic MP4 video files via OpenCV and verifies:
  - Class mapping (exact, HMDB51, UCF101, custom)
  - Video-level train/val/test splitting
  - Frame extraction from real video files
  - Zero data leakage (no source_video appears in >1 split)

Run with:
    python -m pytest tests/test_phase6_real_dataset.py -v
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def _create_dummy_video(path: Path, n_frames: int = 12, size=(128, 128), color=(0, 200, 0)):
    """Create a tiny valid MP4 video file using OpenCV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, size)
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), color, dtype=np.uint8)
        cv2.putText(frame, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def tmp_real_env(tmp_path, monkeypatch):
    import config.settings as s
    import modules.real_dataset as rd

    real_dir = tmp_path / "real"
    meta_dir = tmp_path / "metadata"
    for cls in s.ACTION_CLASSES:
        (real_dir / cls).mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(s, "REAL_DIR", real_dir)
    monkeypatch.setattr(s, "METADATA_DIR", meta_dir)
    monkeypatch.setattr(rd, "REAL_DIR", real_dir)
    monkeypatch.setattr(rd, "METADATA_DIR", meta_dir)

    return tmp_path


class TestClassMapping:

    def test_exact_match(self):
        from modules.real_dataset import resolve_action_class
        assert resolve_action_class("walking") == "walking"
        assert resolve_action_class("Sitting") == "sitting"

    def test_hmdb51_mapping(self):
        from modules.real_dataset import resolve_action_class
        assert resolve_action_class("walk") == "walking"
        assert resolve_action_class("run") == "running"
        assert resolve_action_class("jump") == "jumping"
        assert resolve_action_class("wave") == "waving"
        assert resolve_action_class("sit") == "sitting"

    def test_ucf101_mapping(self):
        from modules.real_dataset import resolve_action_class
        assert resolve_action_class("WalkingWithDog") == "walking"
        assert resolve_action_class("JumpingJack") == "jumping"

    def test_custom_mapping_overrides(self):
        from modules.real_dataset import resolve_action_class
        assert resolve_action_class("MyCustomWave", {"MyCustomWave": "waving"}) == "waving"

    def test_unknown_folder_returns_none(self):
        from modules.real_dataset import resolve_action_class
        assert resolve_action_class("cooking_pasta") is None


class TestLeakageFreeSplitting:

    def test_split_videos_keeps_videos_disjoint(self, tmp_path):
        from modules.real_dataset import split_videos_no_leakage
        vids = {
            "walking": [tmp_path / f"v{i}.mp4" for i in range(6)],
            "running": [tmp_path / f"r{i}.mp4" for i in range(4)],
        }
        splits = split_videos_no_leakage(vids, val_ratio=0.2, test_ratio=0.2, seed=42)

        for cls in ("walking", "running"):
            tr = set(splits["train"][cls])
            va = set(splits["val"][cls])
            te = set(splits["test"][cls])
            assert len(tr) >= 1
            assert len(va) >= 1
            assert len(te) >= 1
            assert tr.isdisjoint(va)
            assert tr.isdisjoint(te)
            assert va.isdisjoint(te)

    def test_prepare_real_dataset_end_to_end(self, tmp_real_env):
        from modules.real_dataset import (
            prepare_real_dataset_from_videos,
            load_real_splits,
            verify_no_data_leakage,
        )

        raw_dir = tmp_real_env / "raw_videos"
        # Use HMDB51-style folder names to test mapping too
        for i in range(4):
            _create_dummy_video(raw_dir / "walk" / f"walk_clip_{i}.mp4", n_frames=10)
            _create_dummy_video(raw_dir / "jump" / f"jump_clip_{i}.mp4", n_frames=10)
        (raw_dir / "ignored_class").mkdir(parents=True, exist_ok=True)

        summary = prepare_real_dataset_from_videos(
            raw_dir,
            frame_interval=5,
            max_frames_per_video=2,
            seed=123,
        )

        assert summary["total_frames"] == 16   # 8 videos * 2 frames each
        assert summary["counts"]["train"] > 0
        assert summary["counts"]["val"] > 0
        assert summary["counts"]["test"] > 0
        assert summary["leakage_free"] is True
        assert summary["overlapping_videos"] == []
        assert "ignored_class" in summary["unmapped_folders"]

        records = load_real_splits()
        assert len(records) == 16
        ok, overlap = verify_no_data_leakage(records)
        assert ok is True
        assert overlap == set()

