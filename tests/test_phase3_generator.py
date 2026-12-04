"""
tests/test_phase3_generator.py
===============================
Phase 3 tests for modules/generator.py

These tests verify:
  - Prompt building logic
  - Metadata CSV read/write
  - Image save and delete via metadata helper
  - SyntheticGenerator object construction
  - Graceful failure when pipeline is not loaded

NOTE: We do NOT test actual image generation (requires diffusers +
      model download). That is verified manually or in the Colab notebook.

Run with:
    python -m pytest tests/test_phase3_generator.py -v
"""

import sys
import csv
import shutil
from pathlib import Path

# ── Make project root importable ────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from modules.generator import (
    build_prompt,
    _write_metadata_row,
    load_metadata_csv,
    delete_image_from_metadata,
    SyntheticGenerator,
    ACTION_PROMPT_TEMPLATES,
    NEGATIVE_PROMPT,
    METADATA_FIELDNAMES,
    _get_metadata_path,
)
from config.settings import ACTION_CLASSES, ENVIRONMENTS, VIEWPOINTS, LIGHTING_CONDITIONS


# ════════════════════════════════════════════════════════════
# FIXTURES
# ════════════════════════════════════════════════════════════

@pytest.fixture(autouse=True)
def clean_test_metadata(tmp_path, monkeypatch):
    """
    Redirect the metadata CSV to a temp file so tests
    don't corrupt the real project metadata.
    """
    # Monkeypatch the METADATA_DIR used by _get_metadata_path
    import modules.generator as gen_module
    real_metadata_dir = gen_module.METADATA_DIR
    monkeypatch.setattr(gen_module, "METADATA_DIR", tmp_path)
    yield
    # tmp_path is cleaned up automatically by pytest


# ════════════════════════════════════════════════════════════
# 1. PROMPT BUILDING
# ════════════════════════════════════════════════════════════

class TestBuildPrompt:

    def test_all_action_classes_have_templates(self):
        """Every action class must have a prompt template."""
        for action in ACTION_CLASSES:
            assert action in ACTION_PROMPT_TEMPLATES, (
                f"No template for action: {action}"
            )

    def test_prompt_contains_action_keyword(self):
        """The built prompt must contain the action word."""
        for action in ACTION_CLASSES:
            prompt = build_prompt(action)
            assert action in prompt.lower(), (
                f"Action word '{action}' missing from prompt: {prompt}"
            )

    def test_prompt_contains_environment(self):
        env = "park"
        prompt = build_prompt("walking", environment=env)
        assert env in prompt

    def test_prompt_contains_viewpoint(self):
        vp = "side view"
        prompt = build_prompt("running", viewpoint=vp)
        assert vp in prompt

    def test_prompt_contains_lighting(self):
        lt = "low lighting"
        prompt = build_prompt("jumping", lighting=lt)
        assert lt in prompt

    def test_custom_suffix_appended(self):
        suffix = "wearing red jacket"
        prompt = build_prompt("waving", custom_suffix=suffix)
        assert suffix in prompt

    def test_empty_custom_suffix_no_trailing_comma(self):
        """Blank custom_suffix must not add an extra comma."""
        prompt = build_prompt("sitting", custom_suffix="")
        assert not prompt.endswith(", ")

    def test_invalid_action_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown action"):
            build_prompt("flying")

    def test_all_environments_substituted(self):
        for env in ENVIRONMENTS:
            prompt = build_prompt("walking", environment=env)
            assert env in prompt

    def test_all_viewpoints_substituted(self):
        for vp in VIEWPOINTS:
            prompt = build_prompt("walking", viewpoint=vp)
            assert vp in prompt

    def test_all_lighting_substituted(self):
        for lt in LIGHTING_CONDITIONS:
            prompt = build_prompt("walking", lighting=lt)
            assert lt in prompt

    def test_negative_prompt_is_non_empty_string(self):
        assert isinstance(NEGATIVE_PROMPT, str)
        assert len(NEGATIVE_PROMPT) > 10


# ════════════════════════════════════════════════════════════
# 2. METADATA CSV
# ════════════════════════════════════════════════════════════

def _make_row(image_id="abc123", action="walking"):
    return {
        "image_id":       image_id,
        "action_class":   action,
        "file_path":      f"/data/synthetic/{action}/{image_id}.png",
        "prompt":         "A person walking...",
        "model":          "runwayml/stable-diffusion-v1-5",
        "steps":          25,
        "guidance_scale": 7.5,
        "width":          512,
        "height":         512,
        "environment":    "park",
        "viewpoint":      "front view",
        "lighting":       "daylight",
        "generated_at":   "2024-01-01T12:00:00",
    }


class TestMetadataCSV:

    def test_write_creates_csv_file(self, tmp_path, monkeypatch):
        import modules.generator as gm
        monkeypatch.setattr(gm, "METADATA_DIR", tmp_path)
        _write_metadata_row(_make_row())
        csv_path = tmp_path / gm.SYNTHETIC_METADATA_FILE
        assert csv_path.exists()

    def test_write_and_read_roundtrip(self, tmp_path, monkeypatch):
        import modules.generator as gm
        monkeypatch.setattr(gm, "METADATA_DIR", tmp_path)
        row = _make_row(image_id="test001")
        _write_metadata_row(row)
        rows = load_metadata_csv()
        assert len(rows) == 1
        assert rows[0]["image_id"] == "test001"

    def test_multiple_rows_written(self, tmp_path, monkeypatch):
        import modules.generator as gm
        monkeypatch.setattr(gm, "METADATA_DIR", tmp_path)
        for i in range(5):
            _write_metadata_row(_make_row(image_id=f"img{i:03d}"))
        rows = load_metadata_csv()
        assert len(rows) == 5

    def test_load_returns_empty_list_if_no_file(self, tmp_path, monkeypatch):
        import modules.generator as gm
        monkeypatch.setattr(gm, "METADATA_DIR", tmp_path)
        rows = load_metadata_csv()
        assert rows == []

    def test_delete_removes_correct_row(self, tmp_path, monkeypatch):
        import modules.generator as gm
        monkeypatch.setattr(gm, "METADATA_DIR", tmp_path)
        _write_metadata_row(_make_row(image_id="keep_me"))
        _write_metadata_row(_make_row(image_id="delete_me"))
        result = delete_image_from_metadata("delete_me")
        assert result is True
        rows = load_metadata_csv()
        ids = [r["image_id"] for r in rows]
        assert "delete_me" not in ids
        assert "keep_me" in ids

    def test_delete_nonexistent_returns_false(self, tmp_path, monkeypatch):
        import modules.generator as gm
        monkeypatch.setattr(gm, "METADATA_DIR", tmp_path)
        result = delete_image_from_metadata("ghost_id")
        assert result is False

    def test_csv_has_correct_headers(self, tmp_path, monkeypatch):
        import modules.generator as gm
        monkeypatch.setattr(gm, "METADATA_DIR", tmp_path)
        _write_metadata_row(_make_row())
        csv_path = tmp_path / gm.SYNTHETIC_METADATA_FILE
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
        for field in METADATA_FIELDNAMES:
            assert field in headers, f"Missing column: {field}"


# ════════════════════════════════════════════════════════════
# 3. SYNTHETIC GENERATOR CLASS
# ════════════════════════════════════════════════════════════

class TestSyntheticGenerator:

    def test_default_model_id(self):
        gen = SyntheticGenerator()
        from config.settings import DEFAULT_GEN_MODEL
        assert gen.model_id == DEFAULT_GEN_MODEL

    def test_custom_model_id(self):
        gen = SyntheticGenerator(model_id="custom/model")
        assert gen.model_id == "custom/model"

    def test_pipeline_not_loaded_at_init(self):
        gen = SyntheticGenerator()
        assert gen.is_loaded is False

    def test_device_info_before_load(self):
        gen = SyntheticGenerator()
        assert gen.device_info() == "Not loaded"

    def test_model_info_before_load(self):
        gen = SyntheticGenerator()
        info = gen.model_info()
        assert info["loaded"] is False
        assert "model_id" in info
        assert "device" in info

    def test_generate_raises_if_pipeline_not_loaded(self):
        gen = SyntheticGenerator()
        with pytest.raises(RuntimeError, match="Pipeline not loaded"):
            gen.generate(action="walking", n_images=1)

