"""
tests/test_phase10_evaluation.py
===============================
Phase 10 tests for modules/evaluation.py

Verifies:
  - Evaluating a saved MobileNetV2 checkpoint on held-out real test samples
  - Accuracy, precision, recall, F1, per-class metrics, and 5x5 confusion matrix
  - Running the full 3-experiment suite (A: real, B: synthetic, C: hybrid)
  - Persisting and reloading experiment_results.json

Run with:
    python -m pytest tests/test_phase10_evaluation.py -v
"""

import sys
from pathlib import Path
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def _make_img(path: Path, color: tuple[int, int, int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path)
    return path


@pytest.fixture()
def tmp_eval_env(tmp_path, monkeypatch):
    import config.settings as s
    import modules.dataset_manager as dm
    import modules.real_dataset as rd
    import modules.training as tr
    import modules.classifier as cl
    import modules.evaluation as ev

    for split in ("synthetic", "real"):
        for cls in s.ACTION_CLASSES:
            (tmp_path / split / cls).mkdir(parents=True, exist_ok=True)

    meta_dir = tmp_path / "metadata"
    ckpt_dir = tmp_path / "checkpoints"
    res_dir = tmp_path / "results"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    for mod in (s, dm):
        monkeypatch.setattr(mod, "SYNTHETIC_DIR", tmp_path / "synthetic")
        monkeypatch.setattr(mod, "REAL_DIR", tmp_path / "real")
        monkeypatch.setattr(mod, "METADATA_DIR", meta_dir)

    monkeypatch.setattr(s, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(cl, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(tr, "CHECKPOINTS_DIR", ckpt_dir)
    monkeypatch.setattr(rd, "REAL_DIR", tmp_path / "real")
    monkeypatch.setattr(rd, "METADATA_DIR", meta_dir)
    monkeypatch.setattr(ev, "RESULTS_DIR", res_dir)

    colors = {
        "walking": (255, 0, 0),
        "running": (0, 255, 0),
        "jumping": (0, 0, 255),
        "waving":  (255, 255, 0),
        "sitting": (255, 0, 255),
    }
    split_rows = []
    for cls, col in colors.items():
        _make_img(tmp_path / "synthetic" / cls / "s1.png", col)
        _make_img(tmp_path / "synthetic" / cls / "s2.png", col)
        r_tr = _make_img(tmp_path / "real" / cls / "r_train.png", col)
        r_te = _make_img(tmp_path / "real" / cls / "r_test.png", col)
        split_rows.append({"image_id": f"{cls}_tr", "action_class": cls, "split": "train", "source_video": f"v_{cls}_tr", "file_path": str(r_tr)})
        split_rows.append({"image_id": f"{cls}_te", "action_class": cls, "split": "test",  "source_video": f"v_{cls}_te", "file_path": str(r_te)})

    rd.save_real_splits(split_rows)
    return tmp_path


class TestEvaluation:

    def test_evaluate_checkpoint_metrics_and_confusion_matrix(self, tmp_eval_env):
        from modules.classifier import build_model, save_checkpoint
        from modules.evaluation import evaluate_checkpoint
        from config.settings import ACTION_CLASSES

        model = build_model(num_classes=5, pretrained=False, freeze_backbone=True)
        ckpt = tmp_eval_env / "checkpoints" / "eval_unit.pth"
        save_checkpoint(model, ACTION_CLASSES, ckpt, metadata={"dataset_mode": "synthetic"})

        res = evaluate_checkpoint(ckpt, batch_size=4, device="cpu")
        assert res["status"] == "completed"
        assert res["test_count"] == 5
        assert 0.0 <= res["accuracy"] <= 1.0
        assert 0.0 <= res["f1_weighted"] <= 1.0
        assert len(res["confusion_matrix"]) == 5
        assert len(res["confusion_matrix"][0]) == 5
        assert set(res["per_class"].keys()) == set(ACTION_CLASSES)

    def test_run_experiment_suite_and_persistence(self, tmp_eval_env):
        from modules.evaluation import (
            run_experiment_suite,
            load_experiment_results,
            EXPERIMENT_CONFIGS,
        )

        suite = run_experiment_suite(
            epochs=1,
            batch_size=4,
            learning_rate=1e-3,
            pretrained=False,
            freeze_backbone=True,
        )

        assert suite["test_count"] == 5
        for exp_name in EXPERIMENT_CONFIGS:
            assert exp_name in suite["experiments"]
            assert suite["experiments"][exp_name]["status"] == "completed"

        loaded = load_experiment_results()
        assert loaded is not None
        assert loaded["test_count"] == 5
        assert len(loaded["experiments"]) == 3

