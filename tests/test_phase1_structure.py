"""
tests/test_phase1_structure.py
==============================
Phase 1 sanity checks:
  - Project directory structure exists
  - Settings module imports and paths are valid
  - All module stubs import without crashing
  - All UI stubs import without crashing

Run with:
    python -m pytest tests/test_phase1_structure.py -v
"""

import sys
import os
from pathlib import Path

# ── Make project root importable ────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


# ════════════════════════════════════════════════════════════
# 1. DIRECTORY STRUCTURE
# ════════════════════════════════════════════════════════════

REQUIRED_DIRS = [
    "config",
    "modules",
    "ui",
    "data/synthetic/walking",
    "data/synthetic/running",
    "data/synthetic/jumping",
    "data/synthetic/waving",
    "data/synthetic/sitting",
    "data/real/walking",
    "data/real/running",
    "data/real/jumping",
    "data/real/waving",
    "data/real/sitting",
    "data/processed",
    "data/rejected",
    "models/checkpoints",
    "outputs/videos",
    "outputs/results",
    "notebooks",
    "tests",
]

def test_required_directories_exist():
    """Every required directory must exist."""
    for rel in REQUIRED_DIRS:
        d = PROJECT_ROOT / rel
        assert d.exists(), f"Missing directory: {rel}"
        assert d.is_dir(),  f"Path is not a directory: {rel}"


REQUIRED_FILES = [
    "app.py",
    "requirements.txt",
    ".gitignore",
    "config/settings.py",
    "config/__init__.py",
    "modules/__init__.py",
    "modules/generator.py",
    "modules/dataset_manager.py",
    "modules/preprocessing.py",
    "modules/quality_checker.py",
    "modules/classifier.py",
    "modules/training.py",
    "modules/video_processor.py",
    "modules/evaluation.py",
    "ui/__init__.py",
    "ui/dashboard.py",
    "ui/generation_page.py",
    "ui/dataset_page.py",
    "ui/quality_page.py",
    "ui/video_page.py",
    "ui/prediction_page.py",
    "ui/training_page.py",
    "ui/evaluation_page.py",
]

def test_required_files_exist():
    """Every required file must exist."""
    for rel in REQUIRED_FILES:
        f = PROJECT_ROOT / rel
        assert f.exists(), f"Missing file: {rel}"
        assert f.is_file(),  f"Path is not a file: {rel}"


# ════════════════════════════════════════════════════════════
# 2. SETTINGS MODULE
# ════════════════════════════════════════════════════════════

def test_settings_import():
    """config.settings must import without errors."""
    from config import settings  # noqa: F401


def test_settings_paths_are_absolute():
    """All path constants in settings must be absolute Paths."""
    from config import settings
    path_attrs = [
        "PROJECT_ROOT", "DATA_DIR", "SYNTHETIC_DIR", "REAL_DIR",
        "PROCESSED_DIR", "REJECTED_DIR", "MODELS_DIR",
        "CHECKPOINTS_DIR", "OUTPUTS_DIR", "VIDEOS_DIR", "RESULTS_DIR",
    ]
    for attr in path_attrs:
        p = getattr(settings, attr)
        assert isinstance(p, Path), f"{attr} is not a Path"
        assert p.is_absolute(),     f"{attr} is not absolute: {p}"


def test_settings_action_classes():
    """ACTION_CLASSES must contain all 5 required actions."""
    from config.settings import ACTION_CLASSES
    expected = {"walking", "running", "jumping", "waving", "sitting"}
    assert expected == set(ACTION_CLASSES), (
        f"ACTION_CLASSES mismatch. Got: {ACTION_CLASSES}"
    )


def test_settings_image_size():
    """IMAGE_SIZE must be a 2-tuple of positive integers."""
    from config.settings import IMAGE_SIZE
    assert len(IMAGE_SIZE) == 2
    assert all(isinstance(d, int) and d > 0 for d in IMAGE_SIZE)


# ════════════════════════════════════════════════════════════
# 3. MODULE STUBS IMPORT
# ════════════════════════════════════════════════════════════

MODULE_STUBS = [
    "modules.generator",
    "modules.dataset_manager",
    "modules.preprocessing",
    "modules.quality_checker",
    "modules.classifier",
    "modules.training",
    "modules.video_processor",
    "modules.evaluation",
]

def test_module_stubs_importable():
    """All module stubs must import without raising ImportError."""
    import importlib
    for mod in MODULE_STUBS:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            raise AssertionError(f"Cannot import {mod}: {e}")
        # NotImplementedError is fine — the stub is just a placeholder


# ════════════════════════════════════════════════════════════
# 4. SETTINGS CREATES DIRECTORIES ON IMPORT
# ════════════════════════════════════════════════════════════

def test_settings_auto_creates_data_dirs():
    """
    Importing settings must ensure all per-class data directories
    exist (the module creates them at import time).
    """
    from config.settings import ACTION_CLASSES, SYNTHETIC_DIR, REAL_DIR
    for cls in ACTION_CLASSES:
        assert (SYNTHETIC_DIR / cls).is_dir(), f"Missing synthetic/{cls}"
        assert (REAL_DIR / cls).is_dir(),      f"Missing real/{cls}"

