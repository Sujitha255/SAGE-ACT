"""
ui/prediction_page.py
=====================
Streamlit page — Video Action Prediction (Phase 8).

Allows the user to:
  1. Upload an MP4 video clip.
  2. Select a trained MobileNetV2 checkpoint.
  3. Configure frame sampling interval.
  4. View extracted frames, per-frame predictions, and aggregated video prediction.
"""

import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

from config.settings import VIDEO_FRAME_SAMPLE_INTERVAL
from modules.dataset_manager import list_trained_models
from modules.video_processor import predict_video


def show():
    st.title("🎯 Video Action Prediction")
    st.caption(
        "Upload a real video clip (.mp4) to extract sampled frames and predict the "
        "human action using a trained MobileNetV2 classifier."
    )

    st.info(
        "ℹ️ **How it works & limitation:** This prototype uses **frame-based classification** "
        "(MobileNetV2 predicts each sampled frame independently, and probabilities are averaged "
        "across frames). It does **not** model temporal motion across frames."
    )

    # ── Select trained model ─────────────────────────────────
    models = list_trained_models()
    if not models:
        st.warning(
            "No trained model checkpoints found in `models/checkpoints/`. "
            "Train a model on the **🏋️ Model Training** page first."
        )
        return

    model_options = {m["name"]: m["path"] for m in models}
    selected_name = st.selectbox(
        "Select Trained Model Checkpoint",
        list(model_options.keys()),
        key="pred_ckpt",
    )
    ckpt_path = model_options[selected_name]

    # ── Upload video & sampling config ───────────────────────
    uploaded = st.file_uploader(
        "Upload Action Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="pred_video_upload",
    )

    c1, c2 = st.columns(2)
    with c1:
        sample_interval = st.slider(
            "Frame Sample Interval (every Nth frame)",
            min_value=1,
            max_value=60,
            value=VIDEO_FRAME_SAMPLE_INTERVAL,
        )
    with c2:
        max_frames = st.slider(
            "Max Sampled Frames",
            min_value=1,
            max_value=50,
            value=16,
        )

    if uploaded is None:
        st.info("Upload an MP4 video above to run action prediction.")
        return

    st.video(uploaded)

    if st.button("🚀 Analyze Video & Predict Action", type="primary", use_container_width=True):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded.read())
            tmp_path = Path(tmp_file.name)

        try:
            with st.spinner("Extracting frames and running MobileNetV2 inference…"):
                res = predict_video(
                    video_path=tmp_path,
                    checkpoint_path=ckpt_path,
                    sample_interval=sample_interval,
                    max_frames=max_frames,
                )
            st.session_state["last_video_pred"] = res
        except Exception as e:
            st.error(f"Prediction failed: {e}")
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    res = st.session_state.get("last_video_pred")
    if not res:
        return

    st.divider()

    # ── Overall Prediction ───────────────────────────────────
    st.subheader("📊 Aggregated Video Prediction")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Action", res["predicted_action"].capitalize())
    m2.metric("Mean Confidence", f"{res['confidence']:.1%}")
    m3.metric("Majority Vote", res["majority_vote_action"].capitalize())
    m4.metric("Sampled Frames", res["sampled_frame_count"])

    # Probability bar chart
    prob_df = pd.DataFrame([
        {"Action": cls.capitalize(), "Mean Probability": prob}
        for cls, prob in res["average_probabilities"].items()
    ]).set_index("Action")
    st.bar_chart(prob_df)

    st.divider()

    # ── Sampled Frames Gallery ───────────────────────────────
    st.subheader("🖼️ Sampled Frames & Per-Frame Predictions")
    frame_preds = res["frame_predictions"]
    for i in range(0, len(frame_preds), 4):
        cols = st.columns(4)
        for col, fp in zip(cols, frame_preds[i: i + 4]):
            with col:
                st.image(fp["pil_image"], use_container_width=True)
                st.caption(
                    f"Frame #{fp['frame_index']} → "
                    f"**{fp['predicted_class'].capitalize()}** ({fp['confidence']:.0%})"
                )
