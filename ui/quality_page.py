"""
ui/quality_page.py
==================
Streamlit page — Synthetic Data Quality Analysis.

Displays:
  - Configurable blur detection & duplicate detection thresholds
  - Optional CLIP action-label similarity scoring
  - Image quality statistics & dataset balance
  - Accepted vs. Rejected image review
  - Action button to move rejected images to data/rejected/
"""

from pathlib import Path
import streamlit as st
import pandas as pd
from PIL import Image

from config.settings import (
    ACTION_CLASSES,
    BLUR_THRESHOLD,
    DUPLICATE_HASH_THRESHOLD,
)
from modules.quality_checker import (
    analyze_dataset_quality,
    apply_quality_decisions,
)


def show():
    st.title("🔍 Synthetic Data Quality Analysis")
    st.caption(
        "Inspect synthetic or real images for readability, dimensions, blur, "
        "near-duplicates, class balance, and optional CLIP action-label similarity."
    )

    # ── Explanation of limitations ───────────────────────────
    with st.expander("ℹ️ How Quality Checks Work & Their Limitations", expanded=False):
        st.markdown(
            """
            1. **Readability & Dimensions:** Verifies the file is not corrupted and fits within
               configured minimum/maximum dimensions.
            2. **Blur Detection (Laplacian Variance):** Measures edge sharpness.
               - *Limitation:* Plain backgrounds or intentional motion blur (e.g., running legs)
                 can produce low scores even when the image is usable. It does **not** measure
                 full human anatomical realism.
            3. **Duplicate Detection (dHash):** Compares 64-bit perceptual fingerprints.
               Images with Hamming distance ≤ threshold are flagged as near-duplicates.
            4. **Optional CLIP Similarity:** Compares the image against `"A person <action>."`.
               - *Limitation:* CLIP scores are **approximate indicators**, not guaranteed
                 correctness. If CLIP cannot load, all other checks still work normally.
            """
        )

    # ── Controls ─────────────────────────────────────────────
    st.subheader("⚙️ Quality Check Settings")
    c1, c2, c3 = st.columns(3)

    with c1:
        split = st.selectbox("Dataset Split", ["synthetic", "real"], key="qc_split")
        action_filter = st.selectbox(
            "Action Class",
            ["All"] + ACTION_CLASSES,
            key="qc_action",
            format_func=lambda x: x.capitalize() if x != "All" else x,
        )

    with c2:
        blur_thresh = st.slider(
            "Blur Threshold (Laplacian Variance)",
            min_value=10.0,
            max_value=500.0,
            value=float(BLUR_THRESHOLD),
            step=10.0,
            help="Images scoring below this value are flagged as blurry.",
        )

    with c3:
        dupe_thresh = st.slider(
            "Duplicate Hash Distance Threshold",
            min_value=0,
            max_value=25,
            value=int(DUPLICATE_HASH_THRESHOLD),
            step=1,
            help="0 = exact visual match; 10 = near-duplicate.",
        )

    use_clip = st.checkbox(
        "Enable Optional CLIP Action-Label Similarity Scoring",
        value=False,
        help="Downloads/loads openai/clip-vit-base-patch32 (~600 MB on first run). "
             "Provides approximate image-to-action alignment scores.",
    )

    run_btn = st.button("🔎 Run Quality Analysis", type="primary", use_container_width=True)

    if run_btn:
        action_arg = None if action_filter == "All" else action_filter
        status_box = st.empty()

        def _cb(msg: str):
            status_box.info(msg)

        with st.spinner("Analyzing images…"):
            report = analyze_dataset_quality(
                split=split,
                action=action_arg,
                blur_threshold=blur_thresh,
                duplicate_threshold=dupe_thresh,
                use_clip=use_clip,
                progress_callback=_cb,
            )

        status_box.empty()
        st.session_state["qc_last_report"] = report

    report = st.session_state.get("qc_last_report")
    if not report:
        st.info("Configure thresholds above and click **Run Quality Analysis**.")
        return

    if report["total"] == 0:
        st.warning(f"No images found in `{report['split']}` for the selected filter.")
        return

    if use_clip and not report["clip_enabled"] and report.get("clip_error"):
        st.warning(
            f"⚠️ CLIP scoring was unavailable and skipped cleanly: `{report['clip_error']}`"
        )

    st.divider()

    # ── Summary Metrics ──────────────────────────────────────
    st.subheader("📊 Quality Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Checked", report["total"])
    m2.metric("✅ Accepted", report["accepted_count"])
    m3.metric("🌫️ Blurry", report["blurry_count"])
    m4.metric("♊ Duplicates", report["duplicate_count"])
    m5.metric("🚫 Invalid", report["invalid_count"])

    # ── Dataset Balance ──────────────────────────────────────
    if report["counts_per_class"]:
        st.subheader("⚖️ Class Balance")
        bal_df = pd.DataFrame([
            {
                "Action": cls.capitalize(),
                "Count": report["counts_per_class"].get(cls, 0),
                "Share (%)": round(report["balance"].get(cls, 0.0) * 100, 1),
            }
            for cls in ACTION_CLASSES
        ])
        st.dataframe(bal_df, use_container_width=True, hide_index=True)

    st.divider()

    # ── Detailed Table ───────────────────────────────────────
    records = report["records"]
    df = pd.DataFrame(records)
    display_cols = [
        "filename", "action_class", "status", "blur_score",
        "width", "height", "is_duplicate",
    ]
    if report["clip_enabled"]:
        display_cols.extend(["clip_score", "clip_top_action"])
    display_cols.append("reason")

    st.subheader("📋 Per-Image Quality Results")
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    # ── Accepted / Rejected Tabs ─────────────────────────────
    tab_acc, tab_rej = st.tabs(["✅ Accepted Images", "❌ Rejected Images"])

    accepted_recs = [r for r in records if r["status"] == "accepted"]
    rejected_recs = [r for r in records if r["status"].startswith("rejected")]

    with tab_acc:
        if not accepted_recs:
            st.info("No accepted images.")
        else:
            _render_preview_grid(accepted_recs)

    with tab_rej:
        if not rejected_recs:
            st.success("No rejected images found!")
        else:
            _render_preview_grid(rejected_recs)

            st.divider()
            col_a, col_b = st.columns(2)
            with col_a:
                copy_proc = st.checkbox(
                    "Also copy accepted images to `data/processed/`",
                    value=False,
                )
            with col_b:
                if st.button("🧹 Move Rejected Images to `data/rejected/`", type="secondary"):
                    res = apply_quality_decisions(
                        records,
                        move_rejected=True,
                        copy_accepted_to_processed=copy_proc,
                    )
                    st.success(
                        f"Moved **{res['moved_rejected']}** rejected image(s) to `data/rejected/`. "
                        f"Copied **{res['copied_accepted']}** accepted image(s)."
                    )
                    st.session_state.pop("qc_last_report", None)
                    st.rerun()


def _render_preview_grid(records: list[dict], max_items: int = 24):
    """Display up to `max_items` image previews in a 4-column grid."""
    shown = records[:max_items]
    for i in range(0, len(shown), 4):
        cols = st.columns(4)
        for col, rec in zip(cols, shown[i: i + 4]):
            with col:
                p = Path(rec["path"])
                if p.exists():
                    try:
                        img = Image.open(p)
                        st.image(img, use_container_width=True)
                    except Exception:
                        st.error("Unreadable")
                st.caption(
                    f"**{rec['action_class']}** | blur: {rec['blur_score']}"
                    + (f" | CLIP: {rec['clip_score']}" if rec.get("clip_score") is not None else "")
                )
                if rec.get("reason"):
                    st.caption(f"⚠️ {rec['reason']}")
