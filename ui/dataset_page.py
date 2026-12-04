"""
ui/dataset_page.py
==================
Streamlit page — Dataset Management.

Shows:
  - Dataset statistics across synthetic / real / processed / rejected
  - Per-class image browsers with preview
  - Balance bar charts
  - Individual image deletion
  - Full-dataset zip download
  - Recent generation activity

STUDENT NOTE:
  This page talks to dataset_manager.py for all data operations.
  It never touches files directly — always goes through the module.
  This separation makes it easy to swap storage backends later.
"""

import io
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for Streamlit
from pathlib import Path
from PIL import Image

from config.settings import ACTION_CLASSES, SYNTHETIC_DIR, REAL_DIR
from modules.dataset_manager import (
    dataset_stats,
    list_images_by_class,
    list_images,
    class_balance_report,
    delete_image,
    delete_all_images,
    export_dataset_zip,
    get_recent_activity,
    list_trained_models,
    count_images,
)


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _balance_bar_chart(split: str):
    """Return a matplotlib Figure for class balance in a split."""
    balance = class_balance_report(split)
    classes = [c.capitalize() for c in balance.keys()]
    fracs   = list(balance.values())
    counts  = [count_images(split, c) for c in ACTION_CLASSES]

    fig, ax = plt.subplots(figsize=(6, 3))
    colors = ["#4A90D9", "#E8623A", "#6ABF69", "#F5A623", "#9B59B6"]
    bars = ax.bar(classes, counts, color=colors[:len(classes)], edgecolor="white")
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_ylabel("Image Count")
    ax.set_title(f"{split.capitalize()} Dataset — Class Distribution")
    ax.set_ylim(0, max(counts + [1]) * 1.2)
    plt.tight_layout()
    return fig


def _render_image_grid(images: list[Path], key_prefix: str, split: str, action: str):
    """Display a 4-column image grid with individual delete buttons."""
    if not images:
        st.caption("No images in this category yet.")
        return

    cols_per_row = 4
    for row_start in range(0, len(images), cols_per_row):
        row_imgs = images[row_start: row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, img_path in zip(cols, row_imgs):
            with col:
                try:
                    pil_img = Image.open(img_path)
                    st.image(pil_img, use_container_width=True)
                    st.caption(img_path.name[:22] + ("…" if len(img_path.name) > 22 else ""))
                except Exception:
                    st.error("Cannot read image")

                btn_key = f"del_{key_prefix}_{img_path.name}"
                if st.button("🗑️ Delete", key=btn_key, use_container_width=True):
                    if delete_image(img_path, remove_metadata=True):
                        st.success(f"Deleted {img_path.name}")
                        st.rerun()
                    else:
                        st.error("Delete failed.")


# ─────────────────────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────────────────────

def show():
    st.title("🗂️ Dataset Management")
    st.caption(
        "Browse, filter, and manage synthetic and real images. "
        "Delete individual images or download entire splits as a zip."
    )

    # ════════════════════════════════════════════════════════
    # SECTION 1 — OVERVIEW STATISTICS
    # ════════════════════════════════════════════════════════
    st.subheader("📊 Dataset Overview")

    stats = dataset_stats()
    syn_total  = stats["synthetic"]["total"]
    real_total = stats["real"]["total"]
    proc_total = stats["processed"]
    rej_total  = stats["rejected"]
    all_total  = stats["total_all"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🎨 Synthetic", syn_total)
    c2.metric("📷 Real",      real_total)
    c3.metric("✅ Processed", proc_total)
    c4.metric("❌ Rejected",  rej_total)
    c5.metric("📦 Total",     all_total)

    # Per-class counts table
    rows = []
    for cls in ACTION_CLASSES:
        rows.append({
            "Action":    cls.capitalize(),
            "Synthetic": stats["synthetic"]["per_class"][cls],
            "Real":      stats["real"]["per_class"][cls],
        })
    df = pd.DataFrame(rows).set_index("Action")
    st.dataframe(df, use_container_width=True)

    st.divider()

    # ════════════════════════════════════════════════════════
    # SECTION 2 — BALANCE CHARTS
    # ════════════════════════════════════════════════════════
    st.subheader("⚖️ Class Balance")
    col_syn, col_real = st.columns(2)
    with col_syn:
        if syn_total > 0:
            fig = _balance_bar_chart("synthetic")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("No synthetic images yet.")
    with col_real:
        if real_total > 0:
            fig = _balance_bar_chart("real")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("No real images yet.")

    if syn_total > 0:
        balance = class_balance_report("synthetic")
        min_cls = min(balance, key=balance.get)
        max_cls = max(balance, key=balance.get)
        ratio   = balance[max_cls] / (balance[min_cls] + 1e-9)
        if ratio > 2:
            st.warning(
                f"⚠️ Imbalanced dataset: **{max_cls}** has "
                f"{ratio:.1f}× more images than **{min_cls}**. "
                "Consider generating more images for under-represented classes."
            )
        else:
            st.success("✅ Synthetic dataset is reasonably balanced.")

    st.divider()

    # ════════════════════════════════════════════════════════
    # SECTION 3 — IMAGE BROWSER
    # ════════════════════════════════════════════════════════
    st.subheader("🖼️ Image Browser")

    tab_syn, tab_real, tab_rej = st.tabs(["🎨 Synthetic", "📷 Real", "❌ Rejected"])

    # ── Synthetic tab ────────────────────────────────────────
    with tab_syn:
        filter_cls = st.selectbox(
            "Filter by Class",
            ["All"] + ACTION_CLASSES,
            key="syn_class_filter",
            format_func=lambda x: x.capitalize() if x != "All" else x,
        )
        classes_to_show = ACTION_CLASSES if filter_cls == "All" else [filter_cls]

        for cls in classes_to_show:
            images = list(list_images("synthetic", cls))
            with st.expander(
                f"**{cls.capitalize()}** — {len(images)} image(s)",
                expanded=(len(images) > 0 and filter_cls != "All"),
            ):
                _render_image_grid(images, f"syn_{cls}", "synthetic", cls)

        # Bulk delete for synthetic
        st.divider()
        st.markdown("**⚠️ Danger Zone**")
        col_del, col_cls = st.columns([3, 1])
        with col_cls:
            del_cls = st.selectbox(
                "Class to delete", ["All"] + ACTION_CLASSES,
                key="syn_del_cls",
                format_func=lambda x: x.capitalize() if x != "All" else x,
            )
        with col_del:
            if st.button("🗑️ Delete All Synthetic Images", type="secondary"):
                action_arg = None if del_cls == "All" else del_cls
                n = delete_all_images("synthetic", action_arg)
                st.success(f"Deleted {n} synthetic images.")
                st.rerun()

    # ── Real tab ─────────────────────────────────────────────
    with tab_real:
        st.info(
            "📌 **Adding real images:** You can either place images directly inside "
            "`data/real/<class>/`, OR extract frames from real video clips below "
            "(splits by video ID to prevent data leakage)."
        )
        with st.expander("🎬 Prepare Real Dataset from Video Folder (UCF101 / HMDB51 / Custom)", expanded=False):
            st.markdown(
                """
                **Supported Public Dataset Class Mappings:**
                - **HMDB51:** `walk` → `walking`, `run` → `running`, `jump` → `jumping`, `wave` → `waving`, `sit` → `sitting`
                - **UCF101:** `WalkingWithDog` → `walking`, `JumpingJack` / `JumpRope` / `LongJump` / `HighJump` → `jumping`
                - **Custom:** Folder names matching `walking`, `running`, `jumping`, `waving`, `sitting`

                *Note: Large datasets like UCF101 (~6.5 GB) are NOT downloaded automatically.
                Download only the class folders you need and enter the parent folder path below.*
                """
            )
            raw_dir_str = st.text_input(
                "Path to folder containing per-class video subfolders",
                placeholder="e.g. D:/datasets/hmdb51_subset",
                key="real_raw_dir",
            )
            c_int, c_max = st.columns(2)
            with c_int:
                frame_int = st.number_input("Frame sample interval", min_value=1, max_value=60, value=10)
            with c_max:
                max_fr = st.number_input("Max frames per video", min_value=1, max_value=100, value=15)

            if st.button("⚙️ Extract & Split Real Videos (Leakage-Free)", key="btn_prep_real"):
                if not raw_dir_str.strip():
                    st.warning("Please enter a valid folder path.")
                else:
                    from modules.real_dataset import prepare_real_dataset_from_videos
                    try:
                        status = st.empty()
                        summary = prepare_real_dataset_from_videos(
                            Path(raw_dir_str.strip()),
                            frame_interval=int(frame_int),
                            max_frames_per_video=int(max_fr),
                            progress_callback=lambda m: status.info(m),
                        )
                        status.empty()
                        st.success(
                            f"✅ Extracted **{summary['total_frames']}** frames "
                            f"(Train: {summary['counts']['train']}, "
                            f"Val: {summary['counts']['val']}, "
                            f"Test: {summary['counts']['test']}). "
                            f"Leakage-free: **{summary['leakage_free']}**"
                        )
                        if summary["unmapped_folders"]:
                            st.warning(f"Skipped unmapped folders: {summary['unmapped_folders']}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Preparation failed: {e}")

        for cls in ACTION_CLASSES:
            images = list(list_images("real", cls))
            with st.expander(
                f"**{cls.capitalize()}** — {len(images)} image(s)",
                expanded=False,
            ):
                _render_image_grid(images, f"real_{cls}", "real", cls)

    # ── Rejected tab ─────────────────────────────────────────
    with tab_rej:
        rejected_images = list(list_images("rejected"))
        st.caption(
            f"{len(rejected_images)} image(s) in rejected folder. "
            "These were filtered out by the Quality Analysis module."
        )
        if rejected_images:
            _render_image_grid(rejected_images, "rej", "rejected", "")
        else:
            st.info("No rejected images yet.")

    st.divider()

    # ════════════════════════════════════════════════════════
    # SECTION 4 — DOWNLOAD
    # ════════════════════════════════════════════════════════
    st.subheader("📥 Download Dataset")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        dl_split = st.selectbox(
            "Split", ["synthetic", "real", "all"], key="dl_split"
        )
    with col_b:
        dl_cls = st.selectbox(
            "Class", ["All"] + ACTION_CLASSES, key="dl_cls",
            format_func=lambda x: x.capitalize() if x != "All" else x,
        )
    with col_c:
        st.write("")
        st.write("")
        dl_btn = st.button("📦 Create Zip", use_container_width=True)

    if dl_btn:
        cls_arg = None if dl_cls == "All" else dl_cls
        with st.spinner("Creating zip archive…"):
            try:
                zip_path = export_dataset_zip(dl_split, cls_arg)
                with open(zip_path, "rb") as f:
                    zip_bytes = f.read()
                st.download_button(
                    label=f"⬇️ Download {zip_path.name}",
                    data=zip_bytes,
                    file_name=zip_path.name,
                    mime="application/zip",
                )
            except ValueError as e:
                st.warning(str(e))
            except Exception as e:
                st.error(f"Export failed: {e}")

    st.divider()

    # ════════════════════════════════════════════════════════
    # SECTION 5 — RECENT ACTIVITY & TRAINED MODELS
    # ════════════════════════════════════════════════════════
    col_act, col_mdl = st.columns(2)

    with col_act:
        st.subheader("🕒 Recent Generation Activity")
        activity = get_recent_activity(5)
        if activity:
            for item in activity:
                st.markdown(
                    f"- **{item.get('action_class','?').capitalize()}** — "
                    f"`{Path(item.get('file_path','')).name}` "
                    f"({item.get('generated_at','')[:19]})"
                )
        else:
            st.caption("No generation activity yet.")

    with col_mdl:
        st.subheader("🧠 Trained Models")
        models = list_trained_models()
        if models:
            for m in models:
                st.markdown(
                    f"- **{m['name']}** — {m['size_mb']} MB "
                    f"(saved {m['modified']})"
                )
        else:
            st.caption("No trained model checkpoints found yet.")
