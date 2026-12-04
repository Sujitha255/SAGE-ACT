"""
ui/dashboard.py
===============
Streamlit Home Dashboard for SAGE-ACT (Phase 11).

Displays:
  - Project overview & research question
  - Live dataset statistics (synthetic, real, classes, processed, rejected)
  - Per-class image distribution chart
  - Recent generation activity
  - Available trained models
  - Latest completed experiment results (if available; never fabricated)
"""

from pathlib import Path
import streamlit as st
import pandas as pd

from config.settings import ACTION_CLASSES, NUM_CLASSES
from modules.dataset_manager import (
    dataset_stats,
    get_recent_activity,
    list_trained_models,
)
from modules.evaluation import load_experiment_results


def show():
    st.markdown(
        """
        <div class="sage-hero">
            <h2>🤖 SAGE-ACT Dashboard</h2>
            <p><strong>Synthetic Action Generation & Enhancement for Action Classification Training</strong></p>
            <p style="margin-top:8px; color:#9ECBFF;">
                <em>Research Question: "Can Generative AI-generated synthetic human action frames improve
                human action recognition performance when combined with limited real-world training data?"</em>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Top KPI Metrics ──────────────────────────────────────
    stats = dataset_stats()
    models = list_trained_models()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🎨 Synthetic Images", stats["synthetic"]["total"])
    c2.metric("📷 Real Images", stats["real"]["total"])
    c3.metric("🏷️ Action Classes", NUM_CLASSES)
    c4.metric("🧠 Trained Models", len(models))
    c5.metric("❌ Rejected Images", stats["rejected"])

    st.divider()

    # ── Per-Class Breakdown ──────────────────────────────────
    st.subheader("📊 Dataset Distribution by Action Class")
    chart_df = pd.DataFrame([
        {
            "Action": cls.capitalize(),
            "Synthetic": stats["synthetic"]["per_class"].get(cls, 0),
            "Real": stats["real"]["per_class"].get(cls, 0),
        }
        for cls in ACTION_CLASSES
    ]).set_index("Action")

    col_tbl, col_cht = st.columns([1, 2])
    with col_tbl:
        st.dataframe(chart_df, use_container_width=True)
    with col_cht:
        st.bar_chart(chart_df)

    st.divider()

    # ── Recent Activity & Available Models ───────────────────
    col_act, col_mdl = st.columns(2)

    with col_act:
        st.subheader("🕒 Recent Generation Activity")
        recent = get_recent_activity(5)
        if recent:
            for item in recent:
                fname = Path(item.get("file_path", "")).name
                act = item.get("action_class", "?").capitalize()
                ts = item.get("generated_at", "")[:19]
                st.markdown(f"- **{act}** — `{fname}` ({ts})")
        else:
            st.caption(
                "No synthetic images generated yet. "
                "Go to **🎨 Synthetic Generation** to create some."
            )

    with col_mdl:
        st.subheader("💾 Available Trained Models")
        if models:
            for m in models:
                st.markdown(
                    f"- **{m['name']}** — {m['size_mb']} MB (modified {m['modified']})"
                )
        else:
            st.caption(
                "No trained checkpoints found yet. "
                "Go to **🏋️ Model Training** to train MobileNetV2."
            )

    st.divider()

    # ── Latest Completed Experiment Results ──────────────────
    st.subheader("📈 Latest Completed Experiment Results")
    suite = load_experiment_results()
    if suite and suite.get("experiments"):
        rows = []
        for exp_name, data in suite["experiments"].items():
            if data.get("status") == "completed":
                rows.append({
                    "Experiment": exp_name,
                    "Train Images": data.get("train_count", "-"),
                    "Test Images": data.get("test_count", "-"),
                    "Accuracy": f"{data['accuracy']:.2%}",
                    "F1-Score (W)": f"{data['f1_weighted']:.2%}",
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Experiments were run but none completed.")
    else:
        st.caption(
            "No completed experiment comparisons yet. "
            "Run **Experiments A, B & C** on the **📈 Evaluation** page."
        )
