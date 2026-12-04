"""
tests/test_phase4_dataset.py
============================
Phase 4 tests for:
  - modules/dataset_manager.py
  - modules/preprocessing.py

Uses temporary directories and synthetic test images
(generated with PIL/NumPy — no diffusers needed).

Run with:
    python -m pytest tests/test_phase4_dataset.py -v
"""

import sys
import csv
import shutil
import numpy as np
from pathlib import Path

import pytest
from PIL import Image, ImageFilter

# ── Project root on path ─────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


# ════════════════════════════════════════════════════════════
# TEST IMAGE FACTORIES
# ════════════════════════════════════════════════════════════

def _make_sharp_image(path: Path, size=(256, 256)) -> Path:
    """Create a sharp checkerboard PNG — high Laplacian variance."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    block = 16
    for y in range(size[1]):
        for x in range(size[0]):
            if (x // block + y // block) % 2 == 0:
                arr[y, x] = [255, 255, 255]
    Image.fromarray(arr).save(path)
    return path


def _make_blurry_image(path: Path, size=(256, 256)) -> Path:
    """Create a heavily blurred solid-colour image — low Laplacian variance."""
    img = Image.new("RGB", size, color=(128, 128, 128))
    # Apply extreme blur
    for _ in range(10):
        img = img.filter(ImageFilter.BLUR)
    img.save(path)
    return path


def _make_duplicate_pair(dir_path: Path) -> tuple[Path, Path]:
    """Create two near-identical images (should be detected as duplicates)."""
    p1 = dir_path / "dup_a.png"
    p2 = dir_path / "dup_b.png"
    _make_sharp_image(p1)
    shutil.copy(p1, p2)         # exact copy → distance == 0
    return p1, p2


def _make_tiny_image(path: Path) -> Path:
    """Create an image smaller than MIN_IMAGE_DIM."""
    Image.new("RGB", (10, 10), color=(0, 0, 0)).save(path)
    return path


def _make_corrupt_file(path: Path) -> Path:
    """Write garbage bytes as a 'PNG' file."""
    path.write_bytes(b"\x00\xff\xab\xcd" * 100)
    return path


# ════════════════════════════════════════════════════════════
# FIXTURES
# ════════════════════════════════════════════════════════════

@pytest.fixture()
def tmp_data(tmp_path, monkeypatch):
    """
    Redirect all data directories to tmp_path so tests
    don't touch the real project data.
    """
    import config.settings as s
    import modules.dataset_manager as dm
    import modules.preprocessing as pp

    # Build temp directory tree mirroring project layout
    for split in ("synthetic", "real", "processed", "rejected"):
        for cls in s.ACTION_CLASSES:
            (tmp_path / split / cls).mkdir(parents=True, exist_ok=True)
        (tmp_path / split).mkdir(parents=True, exist_ok=True)

    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()

    monkeypatch.setattr(s,  "SYNTHETIC_DIR",  tmp_path / "synthetic")
    monkeypatch.setattr(s,  "REAL_DIR",       tmp_path / "real")
    monkeypatch.setattr(s,  "PROCESSED_DIR",  tmp_path / "processed")
    monkeypatch.setattr(s,  "REJECTED_DIR",   tmp_path / "rejected")
    monkeypatch.setattr(s,  "METADATA_DIR",   meta_dir)
    monkeypatch.setattr(dm, "SYNTHETIC_DIR",  tmp_path / "synthetic")
    monkeypatch.setattr(dm, "REAL_DIR",       tmp_path / "real")
    monkeypatch.setattr(dm, "PROCESSED_DIR",  tmp_path / "processed")
    monkeypatch.setattr(dm, "REJECTED_DIR",   tmp_path / "rejected")
    monkeypatch.setattr(dm, "METADATA_DIR",   meta_dir)
    monkeypatch.setattr(pp, "REJECTED_DIR",   tmp_path / "rejected")

    return tmp_path


# ════════════════════════════════════════════════════════════
# 1. DATASET MANAGER — LISTING & COUNTING
# ════════════════════════════════════════════════════════════

class TestDatasetManagerListing:

    def test_list_images_empty(self, tmp_data):
        from modules.dataset_manager import list_images
        imgs = list_images("synthetic", "walking")
        assert imgs == []

    def test_list_images_finds_png(self, tmp_data):
        from modules.dataset_manager import list_images
        p = tmp_data / "synthetic" / "walking" / "test.png"
        _make_sharp_image(p)
        imgs = list_images("synthetic", "walking")
        assert len(imgs) == 1
        assert imgs[0].name == "test.png"

    def test_list_images_all_classes(self, tmp_data):
        from modules.dataset_manager import list_images
        from config.settings import ACTION_CLASSES
        for cls in ACTION_CLASSES:
            _make_sharp_image(tmp_data / "synthetic" / cls / f"{cls}.png")
        imgs = list_images("synthetic")
        assert len(imgs) == len(ACTION_CLASSES)

    def test_count_images_zero(self, tmp_data):
        from modules.dataset_manager import count_images
        assert count_images("synthetic", "running") == 0

    def test_count_images_nonzero(self, tmp_data):
        from modules.dataset_manager import count_images
        for i in range(3):
            _make_sharp_image(tmp_data / "synthetic" / "running" / f"img{i}.png")
        assert count_images("synthetic", "running") == 3

    def test_invalid_split_raises(self, tmp_data):
        from modules.dataset_manager import list_images
        with pytest.raises(ValueError, match="Unknown split"):
            list_images("nonexistent")

    def test_list_images_by_class_returns_dict(self, tmp_data):
        from modules.dataset_manager import list_images_by_class
        from config.settings import ACTION_CLASSES
        result = list_images_by_class("synthetic")
        assert set(result.keys()) == set(ACTION_CLASSES)

    def test_non_image_files_excluded(self, tmp_data):
        from modules.dataset_manager import list_images
        # Create a text file in the walking folder
        (tmp_data / "synthetic" / "walking" / "notes.txt").write_text("hello")
        imgs = list_images("synthetic", "walking")
        assert len(imgs) == 0


# ════════════════════════════════════════════════════════════
# 2. DATASET MANAGER — STATS
# ════════════════════════════════════════════════════════════

class TestDatasetStats:

    def test_stats_all_zero(self, tmp_data):
        from modules.dataset_manager import dataset_stats
        stats = dataset_stats()
        assert stats["synthetic"]["total"] == 0
        assert stats["real"]["total"] == 0
        assert stats["total_all"] == 0

    def test_stats_counts_correctly(self, tmp_data):
        from modules.dataset_manager import dataset_stats
        # Add 2 synthetic walking, 1 synthetic running
        _make_sharp_image(tmp_data / "synthetic" / "walking" / "a.png")
        _make_sharp_image(tmp_data / "synthetic" / "walking" / "b.png")
        _make_sharp_image(tmp_data / "synthetic" / "running" / "c.png")
        stats = dataset_stats()
        assert stats["synthetic"]["total"] == 3
        assert stats["synthetic"]["per_class"]["walking"] == 2
        assert stats["synthetic"]["per_class"]["running"] == 1

    def test_class_balance_sums_to_one(self, tmp_data):
        from modules.dataset_manager import class_balance_report
        from config.settings import ACTION_CLASSES
        for cls in ACTION_CLASSES:
            _make_sharp_image(tmp_data / "synthetic" / cls / f"{cls}.png")
        balance = class_balance_report("synthetic")
        assert abs(sum(balance.values()) - 1.0) < 1e-6

    def test_class_balance_empty_returns_zeros(self, tmp_data):
        from modules.dataset_manager import class_balance_report
        balance = class_balance_report("synthetic")
        assert all(v == 0.0 for v in balance.values())


# ════════════════════════════════════════════════════════════
# 3. DATASET MANAGER — DELETION
# ════════════════════════════════════════════════════════════

class TestDatasetDeletion:

    def test_delete_existing_image(self, tmp_data):
        from modules.dataset_manager import delete_image
        p = tmp_data / "synthetic" / "walking" / "del_me.png"
        _make_sharp_image(p)
        assert p.exists()
        result = delete_image(p, remove_metadata=False)
        assert result is True
        assert not p.exists()

    def test_delete_nonexistent_returns_false(self, tmp_data):
        from modules.dataset_manager import delete_image
        p = tmp_data / "synthetic" / "walking" / "ghost.png"
        assert delete_image(p, remove_metadata=False) is False

    def test_delete_all_images(self, tmp_data):
        from modules.dataset_manager import delete_all_images, count_images
        for i in range(5):
            _make_sharp_image(tmp_data / "synthetic" / "jumping" / f"img{i}.png")
        assert count_images("synthetic", "jumping") == 5
        n = delete_all_images("synthetic", "jumping")
        assert n == 5
        assert count_images("synthetic", "jumping") == 0


# ════════════════════════════════════════════════════════════
# 4. PREPROCESSING — VALIDATION
# ════════════════════════════════════════════════════════════

class TestValidation:

    def test_valid_image_passes(self, tmp_data):
        from modules.preprocessing import validate_image
        p = tmp_data / "valid.png"
        _make_sharp_image(p)
        result = validate_image(p)
        assert result["valid"] is True
        assert result["reason"] == ""
        assert result["width"] == 256
        assert result["height"] == 256

    def test_nonexistent_file_fails(self, tmp_data):
        from modules.preprocessing import validate_image
        result = validate_image(tmp_data / "ghost.png")
        assert result["valid"] is False
        assert "not exist" in result["reason"].lower()

    def test_corrupt_file_fails(self, tmp_data):
        from modules.preprocessing import validate_image
        p = tmp_data / "corrupt.png"
        _make_corrupt_file(p)
        result = validate_image(p)
        assert result["valid"] is False

    def test_tiny_image_fails(self, tmp_data):
        from modules.preprocessing import validate_image
        p = tmp_data / "tiny.png"
        _make_tiny_image(p)
        result = validate_image(p)
        assert result["valid"] is False
        assert "small" in result["reason"].lower()

    def test_empty_file_fails(self, tmp_data):
        from modules.preprocessing import validate_image
        p = tmp_data / "empty.png"
        p.write_bytes(b"")
        result = validate_image(p)
        assert result["valid"] is False


# ════════════════════════════════════════════════════════════
# 5. PREPROCESSING — BLUR DETECTION
# ════════════════════════════════════════════════════════════

class TestBlurDetection:

    def test_sharp_image_high_score(self, tmp_data):
        from modules.preprocessing import compute_blur_score
        p = tmp_data / "sharp.png"
        _make_sharp_image(p)
        score = compute_blur_score(p)
        assert score > 100, f"Sharp image should score >100, got {score}"

    def test_blurry_image_low_score(self, tmp_data):
        from modules.preprocessing import compute_blur_score
        p = tmp_data / "blurry.png"
        _make_blurry_image(p)
        score = compute_blur_score(p)
        assert score < 100, f"Blurry image should score <100, got {score}"

    def test_unreadable_returns_negative(self, tmp_data):
        from modules.preprocessing import compute_blur_score
        p = tmp_data / "bad.png"
        _make_corrupt_file(p)
        assert compute_blur_score(p) < 0

    def test_sharp_not_flagged_as_blurry(self, tmp_data):
        from modules.preprocessing import is_blurry
        p = tmp_data / "sharp2.png"
        _make_sharp_image(p)
        assert not is_blurry(p)

    def test_blurry_flagged_correctly(self, tmp_data):
        from modules.preprocessing import is_blurry
        p = tmp_data / "blurry2.png"
        _make_blurry_image(p)
        assert is_blurry(p)


# ════════════════════════════════════════════════════════════
# 6. PREPROCESSING — DHASH & DUPLICATES
# ════════════════════════════════════════════════════════════

class TestDuplicateDetection:

    def test_dhash_returns_string(self, tmp_data):
        from modules.preprocessing import compute_dhash
        p = tmp_data / "hash_test.png"
        _make_sharp_image(p)
        h = compute_dhash(p)
        assert isinstance(h, str)
        assert len(h) > 0

    def test_identical_images_zero_distance(self, tmp_data):
        from modules.preprocessing import compute_dhash, _hamming_distance
        p1 = tmp_data / "img1.png"
        p2 = tmp_data / "img2.png"
        _make_sharp_image(p1)
        shutil.copy(p1, p2)
        h1 = compute_dhash(p1)
        h2 = compute_dhash(p2)
        assert _hamming_distance(h1, h2) == 0

    def test_different_images_nonzero_distance(self, tmp_data):
        from modules.preprocessing import compute_dhash, _hamming_distance
        p1 = tmp_data / "sharp3.png"
        p2 = tmp_data / "blurry3.png"
        _make_sharp_image(p1)
        _make_blurry_image(p2)
        h1 = compute_dhash(p1)
        h2 = compute_dhash(p2)
        assert _hamming_distance(h1, h2) > 0

    def test_duplicates_detected(self, tmp_data):
        from modules.preprocessing import find_duplicates
        p1, p2 = _make_duplicate_pair(tmp_data)
        dupes = find_duplicates([p1, p2])
        assert len(dupes) == 1

    def test_non_duplicates_not_flagged(self, tmp_data):
        from modules.preprocessing import find_duplicates
        p1 = tmp_data / "sharp_nd.png"
        p2 = tmp_data / "blurry_nd.png"
        _make_sharp_image(p1)
        _make_blurry_image(p2)
        dupes = find_duplicates([p1, p2])
        assert len(dupes) == 0

    def test_get_duplicate_ids_keeps_first(self, tmp_data):
        from modules.preprocessing import get_duplicate_ids
        p1, p2 = _make_duplicate_pair(tmp_data)
        to_remove = get_duplicate_ids([p1, p2])
        assert p1 not in to_remove   # first kept
        assert p2 in to_remove       # second removed


# ════════════════════════════════════════════════════════════
# 7. PREPROCESSING — RESIZE & NORMALISE
# ════════════════════════════════════════════════════════════

class TestResizeNormalise:

    def test_resize_to_target_size(self, tmp_data):
        from modules.preprocessing import resize_image
        from config.settings import IMAGE_SIZE
        img = Image.new("RGB", (640, 480), color=(100, 150, 200))
        resized = resize_image(img)
        assert resized.size == (IMAGE_SIZE[1], IMAGE_SIZE[0])

    def test_resize_converts_rgba_to_rgb(self, tmp_data):
        from modules.preprocessing import resize_image
        img = Image.new("RGBA", (256, 256), color=(255, 0, 0, 128))
        resized = resize_image(img)
        assert resized.mode == "RGB"

    def test_normalize_output_range(self, tmp_data):
        from modules.preprocessing import normalize_array
        # Uniform grey image → all pixel values 0.5 before norm
        arr = np.ones((224, 224, 3), dtype=np.float32) * 0.5
        normed = normalize_array(arr)
        assert normed.shape == (224, 224, 3)
        # Result should be close to (0.5 - mean) / std
        from config.settings import NORMALIZE_MEAN, NORMALIZE_STD
        expected_c0 = (0.5 - NORMALIZE_MEAN[0]) / NORMALIZE_STD[0]
        assert abs(normed[0, 0, 0] - expected_c0) < 1e-5

    def test_preprocess_for_model_returns_correct_shape(self, tmp_data):
        from modules.preprocessing import preprocess_for_model
        from config.settings import IMAGE_SIZE
        p = tmp_data / "model_input.png"
        _make_sharp_image(p, size=(256, 256))
        result = preprocess_for_model(p)
        assert result is not None
        assert result.shape == (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
        assert result.dtype == np.float32

    def test_preprocess_returns_none_for_bad_file(self, tmp_data):
        from modules.preprocessing import preprocess_for_model
        p = tmp_data / "bad_model.png"
        _make_corrupt_file(p)
        result = preprocess_for_model(p)
        assert result is None


# ════════════════════════════════════════════════════════════
# 8. QUALITY REPORT
# ════════════════════════════════════════════════════════════

class TestQualityReport:

    def test_report_valid_sharp_image(self, tmp_data):
        from modules.preprocessing import image_quality_report
        p = tmp_data / "qr_sharp.png"
        _make_sharp_image(p)
        report = image_quality_report(p)
        assert report["valid"] is True
        assert report["is_blurry"] is False
        assert report["accepted"] is True
        assert report["blur_score"] > 0
        assert report["dhash"] is not None

    def test_report_blurry_image_not_accepted(self, tmp_data):
        from modules.preprocessing import image_quality_report
        p = tmp_data / "qr_blurry.png"
        _make_blurry_image(p)
        report = image_quality_report(p)
        assert report["valid"] is True
        assert report["is_blurry"] is True
        assert report["accepted"] is False

    def test_report_invalid_image(self, tmp_data):
        from modules.preprocessing import image_quality_report
        p = tmp_data / "qr_corrupt.png"
        _make_corrupt_file(p)
        report = image_quality_report(p)
        assert report["valid"] is False
        assert report["accepted"] is False

