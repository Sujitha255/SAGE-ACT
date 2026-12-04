"""
ui/evaluation_page.py
=====================
Streamlit page — Experimental Comparison & Evaluation (Phase 10).

Compares:
  - Experiment A: Real data only
  - Experiment B: Synthetic data only
  - Experiment C: Real + Synthetic data

Evaluates all models on the SAME held-out real test set and displays ONLY
results from actual completed experiments.
"""

from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import ACTION_CLASSES, DEFAULT_BATCH_SIZE
from modules.dataset_manager import list_trained_models
from modules.evaluation import (
    get_held_out_test_samples,
    evaluate_checkpoint,
    run_experiment_suite,
    load_experiment_results,
)


def _plot_comparison_bar(completed: dict[str, dict]):
    """Bar chart comparing Accuracy, Precision, Recall, F1 across experiments."""
    exp_names = list(completed.keys())
    metrics = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(labels))
    width = 0.25 if len(exp_names) >= 3 else 0.35

    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = ["#4A90D9", "#E8623A", "#6ABF69"]

    for idx, exp_name in enumerate(exp_names):
        vals = [completed[exp_name].get(m, 0.0) for m in metrics]
        offset = (idx - (len(exp_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=exp_name, color=colors[idx % len(colors)])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Experiment Comparison on Held-Out Real Test Set")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def _plot_confusion_matrix(cm: list[list[int]], class_names: list[str], title: str):
    """Plot a confusion matrix heatmap with cell annotations."""
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([c.capitalize() for c in class_names], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([c.capitalize() for c in class_names], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)

    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j, i, str(arr[i, j]),
                ha="center", va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=9,
            )

    plt.tight_layout()
    return fig


def show():
    st.title("📈 Experimental Comparison & Evaluation")
    st.caption(
        "Compare Real-Only (Exp A), Synthetic-Only (Exp B), and Real + Synthetic (Exp C) "
        "on the same held-out real test dataset."
    )

    test_samples, test_source = get_held_out_test_samples(ACTION_CLASSES)
    st.info(f"🧪 **Evaluation Test Set:** {len(test_samples)} image(s) from `{test_source}`")

    # ── Option 1: Run Full Experiment Suite ──────────────────
    with st.expander("🚀 Run Full Experiment Suite (A, B, C)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            epochs = st.number_input("Epochs per Experiment", min_value=1, max_value=50, value=5)
        with c2:
            batch_size = st.selectbox("Batch Size", [4, 8, 16, 32], index=2, key="eval_bs")
        with c3:
            lr = st.number_input("Learning Rate", min_value=1e-5, max_value=1e-1, value=1e-3, format="%.5f")

        if st.button("▶️ Run Experiments A, B & C", type="primary", disabled=(len(test_samples) == 0)):
            status = st.empty()
            try:
                with st.spinner("Training and evaluating experiments…"):
                    suite_res = run_experiment_suite(
                        epochs=int(epochs),
                        batch_size=int(batch_size),
                        learning_rate=float(lr),
                        progress_callback=lambda m: status.info(m),
                    )
                status.empty()
                st.session_state["eval_suite_results"] = suite_res
                st.success("✅ Experiment suite completed and saved!")
            except Exception as e:
                status.empty()
                st.error(f"Experiment suite failed: {e}")

    # ── Option 2: Evaluate an Existing Checkpoint ────────────
    with st.expander("🔍 Evaluate a Single Saved Checkpoint", expanded=False):
        models = list_trained_models()
        if not models:
            st.caption("No checkpoints found in `models/checkpoints/`.")
        else:
            ckpt_map = {m["name"]: m["path"] for m in models}
            sel = st.selectbox("Checkpoint", list(ckpt_map.keys()), key="eval_single_ckpt")
            if st.button("Evaluate Selected Checkpoint", disabled=(len(test_samples) == 0)):
                try:
                    res = evaluate_checkpoint(ckpt_map[sel], test_samples=test_samples, batch_size=DEFAULT_BATCH_SIZE)
                    st.session_state["eval_single_result"] = res
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")

    single_res = st.session_state.get("eval_single_result")
    if single_res:
        st.subheader(f"Single Checkpoint Result: `{single_res['checkpoint_name']}`")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{single_res['accuracy']:.2%}")
        m2.metric("Precision (Weighted)", f"{single_res['precision_weighted']:.2%}")
        m3.metric("Recall (Weighted)", f"{single_res['recall_weighted']:.2%}")
        m4.metric("F1-Score (Weighted)", f"{single_res['f1_weighted']:.2%}")

    st.divider()

    # ── Display Saved / Completed Experiment Suite ───────────
    suite_res = st.session_state.get("eval_suite_results") or load_experiment_results()
    if not suite_res:
        st.info(
            "No completed experiment suite results found yet. "
            "Run **Experiments A, B & C** above once you have real and synthetic images."
        )
        return

    st.subheader(f"📊 Experiment Comparison (Test Samples: {suite_res.get('test_count', 0)})")
    experiments = suite_res.get("experiments", {})

    completed = {
        name: data for name, data in experiments.items()
        if data.get("status") == "completed"
    }
    skipped = {
        name: data for name, data in experiments.items()
        if data.get("status") != "completed"
    }

    for name, data in skipped.items():
        st.warning(f"⚠️ **{name}** was skipped: {data.get('reason', 'Insufficient data')}")

    if not completed:
        st.warning("No experiments completed successfully.")
        return

    # Comparison table
    summary_rows = []
    for name, d in completed.items():
        summary_rows.append({
            "Experiment": name,
            "Train Images": d.get("train_count", "-"),
            "Test Images": d.get("test_count", "-"),
            "Accuracy": d["accuracy"],
            "Precision (W)": d["precision_weighted"],
            "Recall (W)": d["recall_weighted"],
            "F1-Score (W)": d["f1_weighted"],
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # Comparison chart
    fig_bar = _plot_comparison_bar(completed)
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

    st.divider()

    # Confusion matrices & per-class metrics
    st.subheader("🧩 Confusion Matrices & Per-Class Metrics")
    cols = st.columns(len(completed))
    for col, (name, d) in zip(cols, completed.items()):
        with col:
            fig_cm = _plot_confusion_matrix(d["confusion_matrix"], d["class_names"], name)
            st.pyplot(fig_cm, use_container_width=True)
            plt.close(fig_cm)

            per_cls_df = pd.DataFrame([
                {
                    "Class": cls.capitalize(),
                    "Precision": vals["precision"],
                    "Recall": vals["recall"],
                    "F1": vals["f1_score"],
                    "Support": vals["support"],
                }
                for cls, vals in d["per_class"].items()
            ])
            st.dataframe(per_cls_df, use_container_width=True, hide_index=True)
