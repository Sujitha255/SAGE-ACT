"""
tests/test_phase7_training.py
=============================
Phase 7 tests for modules/classifier.py and modules/training.py

Tests cover:
  - MobileNetV2 model construction & parameter freezing
  - Checkpoint save & load roundtrip
  - Single-image prediction output shape & probabilities
  - Dataset preparation for 'synthetic', 'real', and 'hybrid' modes
  - End-to-end 2-epoch training loop on tiny synthetic test images

Run with:
    python -m pytest tests/test_phase7_training.py -v
"""

import sys
import numpy as np
from pathlib import Path
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def _make_colored_image(path: Path, color: tuple[int, int, int], size=(64, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)
    return path


@pytest.fixture()
def tmp_training_env(tmp_path, monkeypatch):
    import config.settings as s
    import modules.dataset_manager as dm
    import modules.real_dataset as rd
    import modules.training as tr
    import modules.classifier as cl

    for split in ("synthetic", "real"):
        for cls in s.ACTION_CLASSES:
            (tmp_path / split / cls).mkdir(parents=True, exist_ok=True)

    meta_dir = tmp_path / "metadata"
    ckpt_dir = tmp_path / "checkpoints"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for mod in (s, dm):
        monkeypatch.setattr(mod, "SYNTHETIC_DIR", tmp_path / "synthetic")
        monkeypatch.setattr(mod, "REAL_DIR", tmp_path / "real")
        monkeypatch.setattr(mod, "METADATA_DIR", meta_dir)

    monkeypatch.setattr(s, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(cl, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(tr, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(rd, "REAL_DIR", tmp_path / "real")
    monkeypatch.setattr(rd, "METADATA_DIR", meta_dir)

    # Create 2 synthetic images per class
    colors = {
        "walking": (255, 0, 0),
        "running": (0, 255, 0),
        "jumping": (0, 0, 255),
        "waving":  (255, 255, 0),
        "sitting": (255, 0, 255),
    }
    for cls, col in colors.items():
        _make_colored_image(tmp_path / "synthetic" / cls / "s1.png", col)
        _make_colored_image(tmp_path / "synthetic" / cls / "s2.png", col)
        _make_colored_image(tmp_path / "real" / cls / "r1.png", col)
        _make_colored_image(tmp_path / "real" / cls / "r2.png", col)

    return tmp_path


class TestClassifier:

    def test_build_model_output_classes_and_freeze(self):
        from modules.classifier import build_model
        model = build_model(num_classes=5, pretrained=False, freeze_backbone=True)
        # Backbone frozen, classifier trainable
        assert not any(p.requires_grad for p in model.features.parameters())
        assert all(p.requires_grad for p in model.classifier.parameters())
        assert model.classifier[1].out_features == 5

    def test_save_load_and_predict(self, tmp_training_env):
        from modules.classifier import build_model, save_checkpoint, load_checkpoint, predict_image
        from config.settings import ACTION_CLASSES

        model = build_model(num_classes=5, pretrained=False, freeze_backbone=True)
        ckpt_path = tmp_training_env / "checkpoints" / "test_model.pth"
        save_checkpoint(model, ACTION_CLASSES, ckpt_path, metadata={"note": "unit-test"})
        assert ckpt_path.exists()

        loaded_model, classes, meta = load_checkpoint(ckpt_path, device="cpu")
        assert classes == ACTION_CLASSES
        assert meta["note"] == "unit-test"

        img_path = tmp_training_env / "synthetic" / "walking" / "s1.png"
        pred = predict_image(loaded_model, img_path, class_names=classes, device="cpu")
        assert pred["predicted_class"] in ACTION_CLASSES
        assert 0.0 <= pred["confidence"] <= 1.0
        assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-2


class TestTrainingPipeline:

    def test_prepare_datasets_all_modes(self, tmp_training_env):
        from modules.training import prepare_training_datasets

        tr_s, va_s, classes = prepare_training_datasets("synthetic")
        assert len(classes) == 5
        assert len(tr_s) + len(va_s) == 10

        tr_r, va_r, _ = prepare_training_datasets("real")
        assert len(tr_r) + len(va_r) == 10

        tr_h, va_h, _ = prepare_training_datasets("hybrid")
        assert len(tr_h) + len(va_h) == 20

    def test_train_model_runs_and_saves_checkpoint(self, tmp_training_env):
        from modules.training import train_model

        epoch_logs = []
        res = train_model(
            dataset_mode="synthetic",
            epochs=2,
            batch_size=4,
            learning_rate=1e-3,
            pretrained=False,
            freeze_backbone=True,
            checkpoint_name="phase7_test_ckpt",
            progress_callback=lambda info: epoch_logs.append(info),
        )

        assert Path(res["checkpoint_path"]).exists()
        assert len(res["history"]["train_loss"]) == 2
        assert len(res["history"]["val_acc"]) == 2
        assert len(epoch_logs) == 2
        assert 0.0 <= res["best_val_acc"] <= 1.0

