"""
app.py
======
SAGE-ACT — Synthetic Action Generation & Enhancement for
            Action Classification Training

Entry point for the Streamlit web application.

HOW TO RUN:
    streamlit run app.py

STUDENT NOTE:
    This file is the "front door" of the application.
    It sets up the navigation sidebar and routes each
    menu item to the correct UI page module under ui/.
    You should not need to put any business logic here —
    keep it clean and delegate to page modules.
"""

import streamlit as st

# ── Streamlit page config must be the FIRST st.* call ───────
st.set_page_config(
    page_title="SAGE-ACT",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Subtle AI Dashboard CSS ──────────────────────────────────
st.markdown(
    """
    <style>
    /* Styled KPI metric cards */
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
    }
    /* Hero banner */
    .sage-hero {
        background: linear-gradient(135deg, #161B22 0%, #1F2937 100%);
        border: 1px solid #30363D;
        border-left: 5px solid #4A90D9;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .sage-hero h2 {
        margin: 0 0 6px 0;
        color: #FAFAFA;
    }
    .sage-hero p {
        margin: 0;
        color: #C9D1D9;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Import UI pages ──────────────────────────────────────────
from ui import (
    dashboard,
    generation_page,
    dataset_page,
    quality_page,
    video_page,
    prediction_page,
    training_page,
    evaluation_page,
)

# ── Navigation ───────────────────────────────────────────────
PAGES = {
    "🏠  Dashboard":              dashboard,
    "🎨  Synthetic Generation":   generation_page,
    "🗂️  Dataset Management":    dataset_page,
    "🔍  Quality Analysis":       quality_page,
    "🎬  Video Generation":       video_page,
    "🎯  Action Prediction":      prediction_page,
    "🏋️  Model Training":        training_page,
    "📈  Evaluation":             evaluation_page,
}

def main():
    # ── Sidebar branding ─────────────────────────────────────
    st.sidebar.title("SAGE-ACT")
    st.sidebar.caption(
        "Synthetic Action Generation & Enhancement\n"
        "for Action Classification Training"
    )
    st.sidebar.divider()

    # ── Page selection ────────────────────────────────────────
    selected = st.sidebar.radio(
        "Navigate",
        list(PAGES.keys()),
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.caption("© 2024 Final-Year B.Tech Project")

    # ── Render selected page ──────────────────────────────────
    PAGES[selected].show()


if __name__ == "__main__":
    main()

