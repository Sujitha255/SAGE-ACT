"""
ui/generation_page.py
=====================
Streamlit page — Synthetic Image Generation.

This page lets the user:
  1. Pick an action class, environment, viewpoint, lighting.
  2. Set how many images to generate.
  3. Click Generate.
  4. Watch per-image progress.
  5. Browse and save the results.

STUDENT NOTE:
    Streamlit re-runs the entire script from top to bottom on every
    user interaction (button click, slider move, etc.).
    We use st.session_state to remember things between re-runs:
      - the loaded pipeline (so we don't reload the model every click)
      - the list of images generated in this session
"""

import streamlit as st
from pathlib import Path
from PIL import Image

from config.settings import (
    ACTION_CLASSES,
    ENVIRONMENTS,
    VIEWPOINTS,
    LIGHTING_CONDITIONS,
    DEFAULT_GEN_MODEL,
    DEFAULT_DIFFUSION_STEPS,
    DEFAULT_GUIDANCE_SCALE,
    GEN_IMAGE_WIDTH,
    GEN_IMAGE_HEIGHT,
    SYNTHETIC_DIR,
)
from modules.generator import (
    SyntheticGenerator,
    get_generator,
    build_prompt,
    load_metadata_csv,
    ACTION_PROMPT_TEMPLATES,
)


# ─────────────────────────────────────────────────────────────
# SESSION STATE KEYS
# ─────────────────────────────────────────────────────────────

_KEY_GEN     = "generator_instance"      # holds the SyntheticGenerator
_KEY_RESULTS = "generation_results"      # list of dicts from last generate()
_KEY_LOADED  = "pipeline_loaded"         # bool


def _init_session_state():
    """Ensure all session-state keys exist on first page load."""
    if _KEY_GEN     not in st.session_state:
        st.session_state[_KEY_GEN]     = None
    if _KEY_RESULTS not in st.session_state:
        st.session_state[_KEY_RESULTS] = []
    if _KEY_LOADED  not in st.session_state:
        st.session_state[_KEY_LOADED]  = False


# ─────────────────────────────────────────────────────────────
# CHECK DIFFUSERS AVAILABILITY
# ─────────────────────────────────────────────────────────────

def _diffusers_available() -> bool:
    try:
        import diffusers  # noqa: F401
        return True
    except ImportError:
        return False


# ─────────────────────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────────────────────

def show():
    _init_session_state()

    st.title("🎨 Synthetic Image Generation")
    st.caption(
        "Generate realistic human action images using Stable Diffusion. "
        "Images are saved automatically to `data/synthetic/<class>/`."
    )

    # ── Dependency check ─────────────────────────────────────
    if not _diffusers_available():
        st.error(
            "**`diffusers` is not installed.**\n\n"
            "Run the following command and restart the app:\n"
            "```\n"
            "pip install diffusers==0.21.4 accelerate\n"
            "```"
        )
        st.info(
            "💡 Tip: If you are on CPU (no NVIDIA GPU), image generation "
            "will take **5–15 minutes per image**. "
            "Use the Google Colab notebook in `notebooks/generation_demo.ipynb` "
            "for GPU-accelerated generation."
        )
        return   # stop rendering — nothing else works without diffusers

    # ── Hardware warning ─────────────────────────────────────
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    if not has_cuda:
        st.warning(
            "⚠️ **No GPU detected — running on CPU.**  \n"
            "Each image takes ~5–15 minutes to generate on CPU.  \n"
            "For fast generation, use **`notebooks/generation_demo.ipynb`** on Google Colab."
        )
    else:
        gpu_name = torch.cuda.get_device_name(0)
        st.success(f"✅ GPU detected: **{gpu_name}** — generation will be fast.")

    st.divider()

    # ════════════════════════════════════════════════════════
    # SECTION 1 — MODEL CONFIGURATION
    # ════════════════════════════════════════════════════════
    with st.expander("⚙️ Model Configuration", expanded=False):
        model_id = st.text_input(
            "Hugging Face Model ID",
            value=DEFAULT_GEN_MODEL,
            help=(
                "Any Stable Diffusion model from huggingface.co/models. "
                "Default: runwayml/stable-diffusion-v1-5 (~4 GB download on first use)."
            ),
        )
        col_steps, col_gs = st.columns(2)
        with col_steps:
            steps = st.slider(
                "Denoising Steps",
                min_value=10, max_value=50,
                value=DEFAULT_DIFFUSION_STEPS,
                help="More steps → better quality but slower. 20–30 is a good balance.",
            )
        with col_gs:
            guidance = st.slider(
                "Guidance Scale",
                min_value=1.0, max_value=20.0,
                value=float(DEFAULT_GUIDANCE_SCALE), step=0.5,
                help=(
                    "How strictly the model follows the prompt. "
                    "7–10 is recommended. Too high → over-saturated images."
                ),
            )
        col_w, col_h = st.columns(2)
        with col_w:
            gen_width = st.selectbox(
                "Width (px)", [256, 512, 768], index=1,
                help="Larger = higher resolution but slower & more memory."
            )
        with col_h:
            gen_height = st.selectbox(
                "Height (px)", [256, 512, 768], index=1,
            )

    # ── Load / reload model button ───────────────────────────
    col_load, col_status = st.columns([1, 3])
    with col_load:
        load_clicked = st.button(
            "🔄 Load / Reload Model",
            use_container_width=True,
            help="Download (first time) and load the model into memory.",
        )
    with col_status:
        gen: SyntheticGenerator = st.session_state[_KEY_GEN]
        if gen and gen.is_loaded:
            st.success(
                f"Model loaded: `{gen.model_id}` on **{gen.device_info()}**"
            )
        else:
            st.info("Model not loaded yet. Click **Load / Reload Model**.")

    if load_clicked:
        status_placeholder = st.empty()
        with st.spinner("Loading pipeline — this may take a moment…"):
            try:
                new_gen = SyntheticGenerator(model_id=model_id)
                def _cb(msg):
                    status_placeholder.info(msg)
                new_gen.load_pipeline(progress_callback=_cb)
                st.session_state[_KEY_GEN]    = new_gen
                st.session_state[_KEY_LOADED] = True
                status_placeholder.success(
                    f"✅ Model ready on **{new_gen.device_info()}**."
                )
            except Exception as e:
                st.session_state[_KEY_LOADED] = False
                status_placeholder.error(f"❌ Failed to load model: {e}")

    st.divider()

    # ════════════════════════════════════════════════════════
    # SECTION 2 — GENERATION CONTROLS
    # ════════════════════════════════════════════════════════
    st.subheader("🛠️ Generation Settings")

    col1, col2 = st.columns(2)
    with col1:
        action = st.selectbox(
            "Action Class",
            ACTION_CLASSES,
            format_func=lambda x: x.capitalize(),
        )
        environment = st.selectbox(
            "Environment / Background",
            ENVIRONMENTS,
        )
    with col2:
        viewpoint = st.selectbox("Camera Viewpoint", VIEWPOINTS)
        lighting  = st.selectbox("Lighting",         LIGHTING_CONDITIONS)

    n_images = st.number_input(
        "Number of Images to Generate",
        min_value=1, max_value=20, value=1, step=1,
    )

    # ── Show the prompt that will be used ───────────────────
    with st.expander("📝 Preview Prompt", expanded=True):
        custom_suffix = st.text_input(
            "Custom Prompt Addition (optional)",
            value="",
            placeholder="e.g. wearing red jacket, crowded scene",
            help="This text is appended to the default prompt.",
        )
        preview_prompt = build_prompt(
            action=action,
            environment=environment,
            viewpoint=viewpoint,
            lighting=lighting,
            custom_suffix=custom_suffix,
        )
        st.code(preview_prompt, language="text")
        st.caption("Negative prompt (always applied):")
        st.code(
            "blurry, low quality, cropped, out of frame, watermark, "
            "text, logo, deformed, extra limbs, bad anatomy, disfigured, "
            "cartoon, anime, drawing, painting, sketch",
            language="text",
        )

    st.divider()

    # ── Generate button ──────────────────────────────────────
    gen_ready = st.session_state[_KEY_GEN] and st.session_state[_KEY_GEN].is_loaded

    if not gen_ready:
        st.warning("⬆️ Load the model first before generating.")

    generate_clicked = st.button(
        f"🚀 Generate {n_images} Image(s)",
        disabled=not gen_ready,
        use_container_width=True,
        type="primary",
    )

    if generate_clicked and gen_ready:
        progress_box = st.empty()
        progress_bar = st.progress(0, text="Starting generation…")
        generated_this_run = []

        active_gen: SyntheticGenerator = st.session_state[_KEY_GEN]

        def _progress(msg: str):
            progress_box.info(msg)

        with st.spinner("Generating…"):
            results = active_gen.generate(
                action=action,
                environment=environment,
                viewpoint=viewpoint,
                lighting=lighting,
                n_images=n_images,
                steps=steps,
                guidance_scale=guidance,
                width=gen_width,
                height=gen_height,
                custom_suffix=custom_suffix,
                progress_callback=_progress,
            )

        progress_bar.empty()

        if results:
            st.session_state[_KEY_RESULTS] = results
            st.success(
                f"✅ Generated and saved **{len(results)}** image(s) "
                f"to `data/synthetic/{action}/`"
            )
        else:
            progress_box.error(
                "❌ No images were successfully generated. "
                "Check the error messages above."
            )

    st.divider()

    # ════════════════════════════════════════════════════════
    # SECTION 3 — RESULTS GALLERY (this session)
    # ════════════════════════════════════════════════════════
    session_results = st.session_state[_KEY_RESULTS]

    if session_results:
        st.subheader(f"🖼️ Generated Images — This Session ({len(session_results)})")
        _render_gallery(session_results)

    # ════════════════════════════════════════════════════════
    # SECTION 4 — SAVED IMAGE BROWSER (all saved images)
    # ════════════════════════════════════════════════════════
    st.divider()
    st.subheader("📁 Saved Synthetic Images — All Classes")
    _render_saved_browser()


# ─────────────────────────────────────────────────────────────
# HELPER: SESSION RESULTS GALLERY
# ─────────────────────────────────────────────────────────────

def _render_gallery(results: list[dict]):
    """Display a grid of PIL images from a generation result list."""
    n = len(results)
    cols = st.columns(min(n, 4))   # max 4 per row
    for i, item in enumerate(results):
        with cols[i % 4]:
            pil_img = item.get("pil_image")
            if pil_img:
                st.image(
                    pil_img,
                    caption=f"{item['action_class']} — {item['image_id']}",
                    use_container_width=True,
                )
            else:
                st.warning("Image not available.")
            st.caption(f"`{Path(item['file_path']).name}`")


# ─────────────────────────────────────────────────────────────
# HELPER: DISK IMAGE BROWSER
# ─────────────────────────────────────────────────────────────

def _render_saved_browser():
    """Browse all images saved to data/synthetic/ per class."""
    filter_class = st.selectbox(
        "Filter by Action Class",
        ["All"] + ACTION_CLASSES,
        key="browser_class_filter",
    )

    classes_to_show = ACTION_CLASSES if filter_class == "All" else [filter_class]

    total = 0
    for cls in classes_to_show:
        cls_dir = SYNTHETIC_DIR / cls
        images  = sorted(cls_dir.glob("*.png")) + sorted(cls_dir.glob("*.jpg"))
        total  += len(images)

        with st.expander(
            f"**{cls.capitalize()}** — {len(images)} image(s)",
            expanded=(len(images) > 0 and filter_class != "All"),
        ):
            if not images:
                st.caption("No images saved yet.")
                continue

            cols = st.columns(4)
            for i, img_path in enumerate(images):
                with cols[i % 4]:
                    try:
                        img = Image.open(img_path)
                        st.image(img, use_container_width=True)
                        st.caption(img_path.name[:20] + "…")
                    except Exception as e:
                        st.error(f"Cannot read {img_path.name}: {e}")

    if total == 0:
        st.info(
            "No synthetic images saved yet. "
            "Use the **Generate** section above to create some."
        )
    else:
        st.caption(f"Total saved synthetic images: **{total}**")
