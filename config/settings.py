"""
config/settings.py
==================
Central configuration for SAGE-ACT.

All paths, constants, and tunable hyperparameters live here.
Changing a value here affects the whole application — no need
to hunt through individual module files.

STUDENT NOTE:
    Think of this file as the "control panel" of the project.
    Every module imports what it needs from here instead of
    hardcoding values internally.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# ROOT PATHS
# ─────────────────────────────────────────────────────────────

# Project root = the directory that contains THIS file's parent (config/)
# Path(__file__) → .../SAGE-ACT/config/settings.py
# .parent        → .../SAGE-ACT/config/
# .parent.parent → .../SAGE-ACT/          ← project root
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# ─────────────────────────────────────────────────────────────
# DATA PATHS
# ─────────────────────────────────────────────────────────────

DATA_DIR          = PROJECT_ROOT / "data"
SYNTHETIC_DIR     = DATA_DIR / "synthetic"
REAL_DIR          = DATA_DIR / "real"
PROCESSED_DIR     = DATA_DIR / "processed"
REJECTED_DIR      = DATA_DIR / "rejected"
METADATA_DIR      = DATA_DIR / "metadata"

# ─────────────────────────────────────────────────────────────
# MODEL / CHECKPOINT PATHS
# ─────────────────────────────────────────────────────────────

MODELS_DIR        = PROJECT_ROOT / "models"
CHECKPOINTS_DIR   = MODELS_DIR / "checkpoints"

# ─────────────────────────────────────────────────────────────
# OUTPUT PATHS
# ─────────────────────────────────────────────────────────────

OUTPUTS_DIR       = PROJECT_ROOT / "outputs"
VIDEOS_DIR        = OUTPUTS_DIR / "videos"
RESULTS_DIR       = OUTPUTS_DIR / "results"

# ─────────────────────────────────────────────────────────────
# ACTION CLASSES
# ─────────────────────────────────────────────────────────────

ACTION_CLASSES = ["walking", "running", "jumping", "waving", "sitting"]

# Number of output classes for the classifier
NUM_CLASSES = len(ACTION_CLASSES)

# ─────────────────────────────────────────────────────────────
# IMAGE SETTINGS
# ─────────────────────────────────────────────────────────────

# Target size for all images fed into the model (height, width)
IMAGE_SIZE = (224, 224)

# ImageNet normalisation constants used by MobileNetV2
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────────────────────
# GENERATION SETTINGS
# ─────────────────────────────────────────────────────────────

# Default diffusion model from Hugging Face Hub
# "stabilityai/stable-diffusion-2-1-base" is free and ~5 GB.
# Swapped to a lighter model for CPU-friendly prototyping.
DEFAULT_GEN_MODEL = "runwayml/stable-diffusion-v1-5"

# How many denoising steps to run (fewer = faster but lower quality)
DEFAULT_DIFFUSION_STEPS = 25

# Image dimensions for generation (must be multiples of 8)
GEN_IMAGE_WIDTH  = 512
GEN_IMAGE_HEIGHT = 512

# Default guidance scale (how closely to follow the text prompt)
DEFAULT_GUIDANCE_SCALE = 7.5

# Supported environments for prompt building
ENVIRONMENTS = [
    "plain white background",
    "park",
    "indoor room",
    "outdoor street",
    "factory floor",
]

# Supported camera viewpoints
VIEWPOINTS = [
    "front view",
    "side view",
    "rear view",
]

# Supported lighting conditions
LIGHTING_CONDITIONS = [
    "daylight",
    "low lighting",
    "indoor lighting",
]

# ─────────────────────────────────────────────────────────────
# QUALITY THRESHOLDS
# ─────────────────────────────────────────────────────────────

# Laplacian variance below this → image considered blurry
BLUR_THRESHOLD = 100.0

# Minimum and maximum accepted image dimensions (pixels)
MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 4096

# Duplicate detection: perceptual hash distance threshold
# 0 = identical; ≤10 is considered near-duplicate
DUPLICATE_HASH_THRESHOLD = 10

# ─────────────────────────────────────────────────────────────
# TRAINING SETTINGS
# ─────────────────────────────────────────────────────────────

DEFAULT_EPOCHS     = 10
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR         = 1e-3        # Learning rate
DEFAULT_LR_STEP    = 7           # StepLR decay every N epochs
DEFAULT_LR_GAMMA   = 0.1         # Multiply LR by this factor at each step

# Fraction of data used for validation (rest is training)
VALIDATION_SPLIT = 0.2

# Fraction of real data to hold out as the test set
TEST_SPLIT = 0.15

# ─────────────────────────────────────────────────────────────
# VIDEO SETTINGS
# ─────────────────────────────────────────────────────────────

# How many frames to skip between sampled frames during prediction
VIDEO_FRAME_SAMPLE_INTERVAL = 10

# FPS used when assembling a synthetic video from still frames
SYNTHETIC_VIDEO_FPS = 4

# ─────────────────────────────────────────────────────────────
# METADATA FILE NAMES
# ─────────────────────────────────────────────────────────────

SYNTHETIC_METADATA_FILE = "synthetic_metadata.csv"
REAL_METADATA_FILE      = "real_metadata.csv"
RESULTS_FILE            = "experiment_results.json"

# ─────────────────────────────────────────────────────────────
# ENSURE DIRECTORIES EXIST AT IMPORT TIME
# ─────────────────────────────────────────────────────────────

_REQUIRED_DIRS = [
    SYNTHETIC_DIR, REAL_DIR, PROCESSED_DIR, REJECTED_DIR,
    METADATA_DIR, CHECKPOINTS_DIR, VIDEOS_DIR, RESULTS_DIR,
]
# Also create per-class sub-directories inside synthetic/ and real/
for _cls in ACTION_CLASSES:
    _REQUIRED_DIRS.append(SYNTHETIC_DIR / _cls)
    _REQUIRED_DIRS.append(REAL_DIR / _cls)

for _d in _REQUIRED_DIRS:
    _d.mkdir(parents=True, exist_ok=True)

