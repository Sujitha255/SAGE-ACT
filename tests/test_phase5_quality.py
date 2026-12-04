"""
tests/test_phase5_quality.py
============================
Phase 5 tests for modules/quality_checker.py

Tests cover:
  - Single-image quality analysis (valid, blurry, invalid)
  - Dataset-wide quality analysis (blur, duplicates, invalid, balance)
  - Organizing accepted & rejected images via apply_quality_decisions()
  - Optional CLIP scoring with a mock scorer AND graceful fallback when CLIP fails

Run with:
    python -m pytest tests/test_phase5_quality.py -v
"""

import sys
import shutil
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter
import pytest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def _make_sharp_image(path: Path, size=(256, 256), offset: int = 0) -> Path:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    block = 16
    for y in range(size[1]):
        for x in range(size[0]):
            if ((x + offset) // block + (y + offset) // block) % 2 == 0:
                arr[y, x] = [255, 255, 255]
    Image.fromarray(arr).save(path)
    return path


def _make_distinct_sharp_image(path: Path, size=(256, 256)) -> Path:
    """Sharp diagonal stripes so dHash differs from checkerboard."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for y in range(size[1]):
        for x in range(size[0]):
            if (x - y) % 32 < 16:
                arr[y, x] = [240, 200, 100]
    Image.fromarray(arr).save(path)
    return path


def _make_blurry_image(path: Path, size=(256, 256)) -> Path:
    img = Image.new("RGB", size, color=(128, 128, 128))
    for _ in range(5):
        img = img.filter(ImageFilter.BLUR)
    img.save(path)
    return path


@pytest.fixture()
def tmp_quality_env(tmp_path, monkeypatch):
    import config.settings as s
    import modules.dataset_manager as dm
    import modules.preprocessing as pp
    import modules.quality_checker as qc

    for split in ("synthetic", "real", "processed", "rejected"):
        for cls in s.ACTION_CLASSES:
            (tmp_path / split / cls).mkdir(parents=True, exist_ok=True)
        (tmp_path / split).mkdir(parents=True, exist_ok=True)

    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()

    for mod in (s, dm):
        monkeypatch.setattr(mod, "SYNTHETIC_DIR", tmp_path / "synthetic")
        monkeypatch.setattr(mod, "REAL_DIR", tmp_path / "real")
        monkeypatch.setattr(mod, "PROCESSED_DIR", tmp_path / "processed")
        monkeypatch.setattr(mod, "REJECTED_DIR", tmp_path / "rejected")
        monkeypatch.setattr(mod, "METADATA_DIR", meta_dir)

    monkeypatch.setattr(pp, "REJECTED_DIR", tmp_path / "rejected")
    monkeypatch.setattr(qc, "SYNTHETIC_DIR", tmp_path / "synthetic")
    monkeypatch.setattr(qc, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(qc, "REJECTED_DIR", tmp_path / "rejected")

    return tmp_path


class FakeCLIPScorer:
    """Deterministic mock CLIP scorer for testing without downloading weights."""

    def __init__(self, should_load: bool = True):
        self.should_load = should_load
        self.load_error = "Simulated CLIP failure" if not should_load else None
        self.is_loaded = False

    def load(self) -> bool:
        self.is_loaded = self.should_load
        return self.should_load

    def score_image(self, image_path: Path, expected_action=None) -> dict:
        if not self.should_load:
            return {
                "available": False,
                "error": self.load_error,
                "scores": {},
                "top_action": None,
                "expected_score": None,
                "matches_expected": None,
            }
        return {
            "available": True,
            "error": "",
            "scores": {
                "walking": 0.72,
                "running": 0.10,
                "jumping": 0.08,
                "waving": 0.05,
                "sitting": 0.05,
            },
            "top_action": "walking",
            "expected_score": 0.72 if expected_action == "walking" else 0.10,
            "matches_expected": expected_action == "walking",
        }


class TestSingleImageAnalysis:

    def test_analyze_valid_sharp_image(self, tmp_quality_env):
        from modules.quality_checker import analyze_image
        p = tmp_quality_env / "synthetic" / "walking" / "sharp.png"
        _make_sharp_image(p)
        res = analyze_image(p, action_label="walking")
        assert res["valid"] is True
        assert res["is_blurry"] is False
        assert res["status"] == "accepted"

    def test_analyze_blurry_image(self, tmp_quality_env):
        from modules.quality_checker import analyze_image
        p = tmp_quality_env / "synthetic" / "walking" / "blur.png"
        _make_blurry_image(p)
        res = analyze_image(p, action_label="walking", blur_threshold=100.0)
        assert res["valid"] is True
        assert res["is_blurry"] is True
        assert res["status"] == "rejected_blurry"

    def test_analyze_corrupt_image(self, tmp_quality_env):
        from modules.quality_checker import analyze_image
        p = tmp_quality_env / "synthetic" / "walking" / "bad.png"
        p.write_bytes(b"not an image")
        res = analyze_image(p, action_label="walking")
        assert res["valid"] is False
        assert res["status"] == "rejected_invalid"

    def test_analyze_with_mock_clip(self, tmp_quality_env):
        from modules.quality_checker import analyze_image
        p = tmp_quality_env / "synthetic" / "walking" / "clip_ok.png"
        _make_sharp_image(p)
        scorer = FakeCLIPScorer(should_load=True)
        scorer.load()
        res = analyze_image(p, action_label="walking", clip_scorer=scorer, use_clip=True)
        assert res["clip_score"] == 0.72
        assert res["clip_top_action"] == "walking"


class TestDatasetQualityAnalysis:

    def test_full_dataset_analysis_counts(self, tmp_quality_env):
        from modules.quality_checker import analyze_dataset_quality

        walk_dir = tmp_quality_env / "synthetic" / "walking"
        run_dir = tmp_quality_env / "synthetic" / "running"

        sharp1 = _make_sharp_image(walk_dir / "sharp1.png")
        shutil.copy(sharp1, walk_dir / "sharp1_dup.png")   # duplicate
        _make_distinct_sharp_image(run_dir / "run_sharp.png")
        _make_blurry_image(run_dir / "run_blur.png")
        (run_dir / "corrupt.png").write_bytes(b"corrupt")

        report = analyze_dataset_quality(
            split="synthetic",
            blur_threshold=100.0,
            duplicate_threshold=10,
            use_clip=False,
        )

        assert report["total"] == 5
        assert report["accepted_count"] == 2
        assert report["duplicate_count"] == 1
        assert report["blurry_count"] == 1
        assert report["invalid_count"] == 1
        assert report["clip_enabled"] is False

    def test_clip_failure_does_not_crash_analysis(self, tmp_quality_env):
        from modules.quality_checker import analyze_dataset_quality

        p = tmp_quality_env / "synthetic" / "walking" / "ok.png"
        _make_sharp_image(p)

        failing_clip = FakeCLIPScorer(should_load=False)
        report = analyze_dataset_quality(
            split="synthetic",
            use_clip=True,
            clip_scorer=failing_clip,
        )

        assert report["total"] == 1
        assert report["accepted_count"] == 1
        assert report["clip_enabled"] is False
        assert "Simulated CLIP failure" in report["clip_error"]

    def test_apply_quality_decisions_moves_rejected_and_copies_accepted(self, tmp_quality_env):
        from modules.quality_checker import analyze_dataset_quality, apply_quality_decisions

        walk_dir = tmp_quality_env / "synthetic" / "walking"
        _make_sharp_image(walk_dir / "good.png")
        _make_blurry_image(walk_dir / "bad.png")

        report = analyze_dataset_quality(split="synthetic")
        res = apply_quality_decisions(
            report["records"],
            move_rejected=True,
            copy_accepted_to_processed=True,
        )

        assert res["moved_rejected"] == 1
        assert res["copied_accepted"] == 1
        assert (tmp_quality_env / "rejected" / "walking_bad.png").exists()
        assert (tmp_quality_env / "processed" / "walking" / "good.png").exists()
        assert not (walk_dir / "bad.png").exists()

