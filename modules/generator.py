"""
modules/generator.py
====================
Synthetic image generation using Hugging Face Diffusers.

This module wraps a Stable Diffusion pipeline and provides:
  - Reusable prompt templates per action class
  - Support for environments, viewpoints and lighting conditions
  - Automatic image saving with metadata tracking
  - Graceful CPU fallback when no GPU is available
  - Configurable model selection (change the model in settings.py)

STUDENT EXPLANATION:
  Stable Diffusion is a "text-to-image" model. You give it a text
  description (called a "prompt") and it generates a matching image.
  It works by starting with random noise and slowly "denoising" it
  into a coherent image, guided by your text. Each denoising step
  runs a neural network, which is why it is slow on CPU.

  We wrap this in a class (SyntheticGenerator) so the heavy model
  is loaded only ONCE and reused for every generation call.
"""

import os
import csv
import uuid
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image

# ── Project imports ───────────────────────────────────────────
from config.settings import (
    ACTION_CLASSES,
    SYNTHETIC_DIR,
    METADATA_DIR,
    SYNTHETIC_METADATA_FILE,
    DEFAULT_GEN_MODEL,
    DEFAULT_DIFFUSION_STEPS,
    GEN_IMAGE_WIDTH,
    GEN_IMAGE_HEIGHT,
    DEFAULT_GUIDANCE_SCALE,
    ENVIRONMENTS,
    VIEWPOINTS,
    LIGHTING_CONDITIONS,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# PROMPT TEMPLATES
# ─────────────────────────────────────────────────────────────
# Each template describes the action in photographic detail.
# {environment}, {viewpoint} and {lighting} are filled at runtime.
#
# STUDENT NOTE:
#   Good prompts for Stable Diffusion should be descriptive and
#   specific. Negative prompts tell the model what to AVOID.
#   "full body" and "realistic" push the model toward the kind
#   of images we need for action recognition training.

ACTION_PROMPT_TEMPLATES = {
    "walking": (
        "A person walking, full body shot, natural stride, "
        "{environment}, {viewpoint}, {lighting}, photorealistic, "
        "sharp focus, high quality, 4K"
    ),
    "running": (
        "A person running fast, full body shot, dynamic pose, "
        "motion blur on legs, {environment}, {viewpoint}, "
        "{lighting}, photorealistic, sharp focus, high quality"
    ),
    "jumping": (
        "A person jumping in the air, full body shot, both feet "
        "off the ground, arms raised, {environment}, {viewpoint}, "
        "{lighting}, photorealistic, sharp focus, high quality"
    ),
    "waving": (
        "A person waving their hand, full body shot, arm raised "
        "and hand open, {environment}, {viewpoint}, {lighting}, "
        "photorealistic, sharp focus, high quality"
    ),
    "sitting": (
        "A person sitting down, full body shot, relaxed posture, "
        "{environment}, {viewpoint}, {lighting}, photorealistic, "
        "sharp focus, high quality"
    ),
}

# Negative prompt applied to all generations to suppress common artifacts
NEGATIVE_PROMPT = (
    "blurry, low quality, cropped, out of frame, watermark, "
    "text, logo, deformed, extra limbs, bad anatomy, disfigured, "
    "cartoon, anime, drawing, painting, sketch"
)

# ─────────────────────────────────────────────────────────────
# METADATA HELPERS
# ─────────────────────────────────────────────────────────────

METADATA_FIELDNAMES = [
    "image_id",
    "action_class",
    "file_path",
    "prompt",
    "model",
    "steps",
    "guidance_scale",
    "width",
    "height",
    "environment",
    "viewpoint",
    "lighting",
    "generated_at",
]


def _get_metadata_path() -> Path:
    return METADATA_DIR / SYNTHETIC_METADATA_FILE


def _write_metadata_row(row: dict) -> None:
    """Append one row to the synthetic metadata CSV.
    Creates the file with headers if it does not exist yet."""
    csv_path = _get_metadata_path()
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_metadata_csv() -> list[dict]:
    """Return all rows in the synthetic metadata CSV as a list of dicts."""
    csv_path = _get_metadata_path()
    if not csv_path.exists():
        return []
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def delete_image_from_metadata(image_id: str) -> bool:
    """Remove a row by image_id. Returns True if a row was removed."""
    csv_path = _get_metadata_path()
    if not csv_path.exists():
        return False
    rows = load_metadata_csv()
    new_rows = [r for r in rows if r["image_id"] != image_id]
    if len(new_rows) == len(rows):
        return False          # nothing removed
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDNAMES)
        writer.writeheader()
        writer.writerows(new_rows)
    return True


# ─────────────────────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────────────────────

def build_prompt(
    action: str,
    environment: str = "plain white background",
    viewpoint: str = "front view",
    lighting: str = "daylight",
    custom_suffix: str = "",
) -> str:
    """
    Build a text prompt for the given action and scene settings.

    Parameters
    ----------
    action       : one of ACTION_CLASSES
    environment  : one of ENVIRONMENTS
    viewpoint    : one of VIEWPOINTS
    lighting     : one of LIGHTING_CONDITIONS
    custom_suffix: optional extra text the user can append

    Returns
    -------
    A fully formed prompt string ready for the diffusion model.
    """
    if action not in ACTION_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unknown action '{action}'. "
            f"Choose from: {ACTION_CLASSES}"
        )
    template = ACTION_PROMPT_TEMPLATES[action]
    prompt = template.format(
        environment=environment,
        viewpoint=viewpoint,
        lighting=lighting,
    )
    if custom_suffix and custom_suffix.strip():
        prompt = f"{prompt}, {custom_suffix.strip()}"
    return prompt


# ─────────────────────────────────────────────────────────────
# GENERATOR CLASS
# ─────────────────────────────────────────────────────────────

class SyntheticGenerator:
    """
    Wraps a Stable Diffusion pipeline for action image generation.

    Usage
    -----
        gen = SyntheticGenerator()
        gen.load_pipeline()          # downloads / loads the model once
        result = gen.generate(
            action="walking",
            environment="park",
            viewpoint="side view",
            lighting="daylight",
            n_images=3,
        )
        # result is a list of dicts, each with 'image_id', 'file_path', etc.

    STUDENT NOTE:
        We load the pipeline ONCE and keep it in self.pipe.
        Loading takes time and memory — do it once and reuse.
        Each generate() call reuses the already-loaded pipeline.
    """

    def __init__(self, model_id: Optional[str] = None):
        self.model_id = model_id or DEFAULT_GEN_MODEL
        self.pipe = None          # holds the loaded pipeline
        self._device = None       # "cuda" or "cpu"

    # ── Loading ──────────────────────────────────────────────

    def load_pipeline(self, progress_callback=None) -> None:
        """
        Load the Stable Diffusion pipeline from Hugging Face.

        Parameters
        ----------
        progress_callback : optional callable(message: str) for UI updates

        Raises
        ------
        ImportError   if diffusers is not installed
        RuntimeError  if the model cannot be loaded
        """
        # 1. Check diffusers is available
        try:
            import torch
            from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        except ImportError as e:
            raise ImportError(
                "The 'diffusers' package is not installed.\n"
                "Install it with:  pip install diffusers==0.21.4\n"
                f"Original error: {e}"
            ) from e

        # 2. Determine device
        import torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        if progress_callback:
            progress_callback(
                f"Loading model '{self.model_id}' on {self._device.upper()}…\n"
                "(First run will download ~4 GB — subsequent runs use cache)"
            )

        # 3. Choose dtype: float16 on GPU (faster/smaller), float32 on CPU
        dtype = torch.float16 if self._device == "cuda" else torch.float32

        # 4. Load the pipeline
        #    safety_checker=None removes the NSFW filter to avoid false
        #    positives on action poses — this is acceptable for academic use.
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

        # 5. Use DPMSolver scheduler — faster convergence, fewer steps needed
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )

        # 6. Move to device
        self.pipe = self.pipe.to(self._device)

        # 7. CPU memory optimisation: enable attention slicing
        #    (reduces peak RAM usage at the cost of a little speed)
        if self._device == "cpu":
            self.pipe.enable_attention_slicing()

        if progress_callback:
            progress_callback(f"✅ Model ready on {self._device.upper()}.")

    @property
    def is_loaded(self) -> bool:
        return self.pipe is not None

    # ── Generation ───────────────────────────────────────────

    def generate(
        self,
        action: str,
        environment: str = "plain white background",
        viewpoint: str = "front view",
        lighting: str = "daylight",
        n_images: int = 1,
        steps: int = DEFAULT_DIFFUSION_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        width: int = GEN_IMAGE_WIDTH,
        height: int = GEN_IMAGE_HEIGHT,
        custom_suffix: str = "",
        progress_callback=None,
    ) -> list[dict]:
        """
        Generate `n_images` synthetic images for the given action.

        Parameters
        ----------
        action         : action class label (must be in ACTION_CLASSES)
        environment    : scene background
        viewpoint      : camera angle
        lighting       : lighting condition
        n_images       : how many images to generate
        steps          : number of diffusion denoising steps
        guidance_scale : how strictly to follow the prompt (7-10 is good)
        width / height : output image size (must be multiples of 8)
        custom_suffix  : extra text appended to the prompt
        progress_callback : callable(message) for status updates

        Returns
        -------
        list of dicts, one per successfully saved image:
            {
              "image_id"   : str,
              "file_path"  : str (absolute path),
              "prompt"     : str,
              "action"     : str,
              "pil_image"  : PIL.Image (for immediate display),
              ...
            }

        Raises
        ------
        RuntimeError if the pipeline has not been loaded yet.
        """
        if not self.is_loaded:
            raise RuntimeError(
                "Pipeline not loaded. Call load_pipeline() first."
            )

        # Build the prompt once and reuse for all images in this batch
        prompt = build_prompt(
            action=action,
            environment=environment,
            viewpoint=viewpoint,
            lighting=lighting,
            custom_suffix=custom_suffix,
        )

        results = []
        save_dir = SYNTHETIC_DIR / action
        save_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n_images):
            if progress_callback:
                progress_callback(
                    f"Generating image {i + 1}/{n_images} for '{action}'…"
                )

            try:
                import torch
                output = self.pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    num_images_per_prompt=1,
                )
                pil_image: Image.Image = output.images[0]

            except Exception as e:
                logger.error(
                    f"Generation failed for image {i+1}/{n_images}: {e}"
                )
                if progress_callback:
                    progress_callback(
                        f"❌ Image {i+1} failed: {e}"
                    )
                continue    # Skip this image, don't add it to results

            # ── Save image ───────────────────────────────────
            image_id = uuid.uuid4().hex[:12]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{action}_{timestamp}_{image_id}.png"
            file_path = save_dir / filename

            try:
                pil_image.save(file_path, format="PNG")
            except Exception as e:
                logger.error(f"Could not save image to {file_path}: {e}")
                if progress_callback:
                    progress_callback(f"❌ Save failed for image {i+1}: {e}")
                continue

            # ── Record metadata ──────────────────────────────
            metadata_row = {
                "image_id":       image_id,
                "action_class":   action,
                "file_path":      str(file_path),
                "prompt":         prompt,
                "model":          self.model_id,
                "steps":          steps,
                "guidance_scale": guidance_scale,
                "width":          width,
                "height":         height,
                "environment":    environment,
                "viewpoint":      viewpoint,
                "lighting":       lighting,
                "generated_at":   datetime.now().isoformat(),
            }
            _write_metadata_row(metadata_row)

            result_entry = {
                **metadata_row,
                "pil_image": pil_image,
            }
            results.append(result_entry)

            if progress_callback:
                progress_callback(
                    f"✅ Saved: {filename}"
                )

        return results

    # ── Info helpers ─────────────────────────────────────────

    def device_info(self) -> str:
        """Return a short string describing the compute device."""
        if self._device is None:
            return "Not loaded"
        return self._device.upper()

    def model_info(self) -> dict:
        return {
            "model_id": self.model_id,
            "device":   self.device_info(),
            "loaded":   self.is_loaded,
        }


# ─────────────────────────────────────────────────────────────
# MODULE-LEVEL SINGLETON
# ─────────────────────────────────────────────────────────────
# We keep ONE generator instance for the whole Streamlit session.
# Streamlit re-runs the script on every interaction; using
# st.session_state (in the UI layer) prevents reloading the model.
#
# This factory function is called from the UI page.

_generator_instance: Optional[SyntheticGenerator] = None


def get_generator(model_id: Optional[str] = None) -> SyntheticGenerator:
    """Return the module-level generator instance (creates if needed)."""
    global _generator_instance
    if _generator_instance is None or (
        model_id and model_id != _generator_instance.model_id
    ):
        _generator_instance = SyntheticGenerator(model_id=model_id)
    return _generator_instance
