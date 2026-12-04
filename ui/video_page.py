"""
ui/video_page.py
================
Streamlit page — Synthetic Frame Sequence Video Assembly (Phase 9).

Allows the user to:
  - Select an action class and source images
  - Order selected frames
  - Configure FPS and per-frame repeat count (frame duration)
  - Assemble an MP4 video clip using OpenCV
  - Preview and download the generated video
"""

from pathlib import Path
import streamlit as st
from PIL import Image

from config.settings import (
    ACTION_CLASSES,
    SYNTHETIC_VIDEO_FPS,
    VIDEOS_DIR,
)
from modules.dataset_manager import list_images
from modules.video_processor import assemble_video_from_images


def show():
    st.title("🎬 Synthetic Video Generation (Frame Sequence)")
    st.caption(
        "Assemble ordered synthetic (or real) action frames into a short MP4 video clip."
    )

    st.warning(
        "⚠️ **Temporal Consistency Note:** Assembling independently generated still images "
        "into a video sequence creates a visual slideshow/prototype, **not** smooth continuous "
        "motion. Frame assembly alone does not guarantee temporal consistency."
    )

    # ── Select Source Images ─────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        split = st.selectbox("Source Split", ["synthetic", "real"], key="vid_split")
    with c2:
        action = st.selectbox(
            "Action Class",
            ACTION_CLASSES,
            key="vid_action",
            format_func=lambda x: x.capitalize(),
        )

    available = list_images(split, action)
    if not available:
        st.info(
            f"No images found in `{split}/{action}/`. "
            "Generate or add images first before assembling a video."
        )
        return

    name_to_path = {p.name: p for p in available}
    selected_names = st.multiselect(
        "Select & Order Frames (selected order = video frame order)",
        options=list(name_to_path.keys()),
        default=list(name_to_path.keys())[:min(8, len(available))],
        key="vid_selected_frames",
    )

    if not selected_names:
        st.warning("Select at least one frame to assemble a video.")
        return

    # ── Preview selected sequence ────────────────────────────
    with st.expander(f"🖼️ Frame Sequence Preview ({len(selected_names)} frames)", expanded=True):
        cols = st.columns(min(4, len(selected_names)))
        for idx, fname in enumerate(selected_names[:8]):
            with cols[idx % min(4, len(selected_names))]:
                try:
                    st.image(Image.open(name_to_path[fname]), use_container_width=True)
                    st.caption(f"#{idx + 1}: {fname[:18]}")
                except Exception:
                    st.error("Unreadable")
        if len(selected_names) > 8:
            st.caption(f"…and {len(selected_names) - 8} more frame(s).")

    st.divider()

    # ── Video Assembly Controls ──────────────────────────────
    st.subheader("⚙️ Video Assembly Controls")
    v1, v2, v3 = st.columns(3)
    with v1:
        fps = st.slider(
            "Frame Rate (FPS)",
            min_value=1,
            max_value=30,
            value=int(SYNTHETIC_VIDEO_FPS),
        )
    with v2:
        repeat_each = st.slider(
            "Frames per Image (Duration Multiplier)",
            min_value=1,
            max_value=10,
            value=2,
            help="Higher = each image stays on screen longer.",
        )
    with v3:
        out_name = st.text_input(
            "Output Filename",
            value=f"{action}_sequence.mp4",
        )

    if st.button("🎬 Assemble Video", type="primary", use_container_width=True):
        ordered_paths = [name_to_path[n] for n in selected_names]
        fname = out_name.strip() or f"{action}_sequence.mp4"
        if not fname.endswith(".mp4"):
            fname += ".mp4"
        out_path = VIDEOS_DIR / fname

        try:
            with st.spinner("Assembling MP4 video…"):
                saved_path = assemble_video_from_images(
                    image_paths=ordered_paths,
                    output_path=out_path,
                    fps=float(fps),
                    repeat_each=int(repeat_each),
                )
            st.session_state["last_assembled_video"] = str(saved_path)
            st.success(f"✅ Video saved to `outputs/videos/{saved_path.name}`")
        except Exception as e:
            st.error(f"Video assembly failed: {e}")

    last_vid = st.session_state.get("last_assembled_video")
    if last_vid and Path(last_vid).exists():
        st.divider()
        st.subheader("▶️ Generated Video Preview & Download")
        vid_bytes = Path(last_vid).read_bytes()
        st.video(vid_bytes)
        st.download_button(
            label=f"⬇️ Download {Path(last_vid).name}",
            data=vid_bytes,
            file_name=Path(last_vid).name,
            mime="video/mp4",
        )
