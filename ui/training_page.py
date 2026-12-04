"""
ui/training_page.py
===================
Streamlit page — Action Recognition Model Training (MobileNetV2).

Lets the user:
  - Choose dataset configuration: Real Only / Synthetic Only / Real + Synthetic
  - Configure epochs, batch size, learning rate, transfer learning options
  - Train MobileNetV2 with live epoch progress
  - View training & validation loss and accuracy plots
  - Browse saved model checkpoints
"""

from pathlib import Path
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import (
    DEFAULT_EPOCHS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LR,
)
from modules.dataset_manager import list_trained_models
from modules.training import prepare_training_datasets, train_model


DATASET_MODE_LABELS = {
    "Real Only (Experiment A)": "real",
    "Synthetic Only (Experiment B)": "synthetic",
    "Real + Synthetic (Experiment C)": "hybrid",
}


def _plot_training_history(history: dict):
    """Plot training/validation loss and accuracy side by side."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax1.set_title("Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], marker="o", label="Train Acc")
    ax2.plot(epochs, history["val_acc"], marker="s", label="Val Acc")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def show():
    st.title("🏋️ Model Training (MobileNetV2 Transfer Learning)")
    st.caption(
        "Train a 5-class action recognition classifier using Real, Synthetic, "
        "or Hybrid (Real + Synthetic) datasets."
    )

    # ── Dataset Configuration ────────────────────────────────
    st.subheader("1. Select Dataset Configuration")
    mode_label = st.selectbox(
        "Training Dataset",
        list(DATASET_MODE_LABELS.keys()),
        key="train_dataset_mode",
    )
    dataset_mode = DATASET_MODE_LABELS[mode_label]

    train_samples, val_samples, _ = prepare_training_datasets(dataset_mode)
    c1, c2 = st.columns(2)
    c1.metric("Training Samples", len(train_samples))
    c2.metric("Validation Samples", len(val_samples))

    if len(train_samples) == 0:
        st.warning(
            f"No training images available for **{mode_label}**. "
            "Please generate synthetic images or add real images first."
        )

    st.divider()

    # ── Hyperparameters ──────────────────────────────────────
    st.subheader("2. Training Hyperparameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input("Epochs", min_value=1, max_value=100, value=DEFAULT_EPOCHS, step=1)
    with col2:
        batch_size = st.selectbox("Batch Size", [4, 8, 16, 32, 64], index=2)
    with col3:
        lr = st.number_input(
            "Learning Rate",
            min_value=1e-5,
            max_value=1e-1,
            value=float(DEFAULT_LR),
            format="%.5f",
        )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        pretrained = st.checkbox("Use ImageNet Pretrained Weights", value=True)
    with col_b:
        freeze_backbone = st.checkbox(
            "Freeze Backbone (Transfer Learning)",
            value=True,
            help="Recommended for small datasets and fast CPU training.",
        )
    with col_c:
        ckpt_name = st.text_input(
            "Checkpoint Name (optional)",
            value=f"mobilenetv2_{dataset_mode}",
            help="Saved to models/checkpoints/<name>.pth",
        )

    # ── Train Button ─────────────────────────────────────────
    train_btn = st.button(
        "🚀 Start Training",
        type="primary",
        use_container_width=True,
        disabled=(len(train_samples) == 0),
    )

    if train_btn:
        progress_bar = st.progress(0, text="Initializing MobileNetV2…")
        status_text = st.empty()

        def _on_epoch(info: dict):
            ep = info["epoch"]
            tot = info["epochs"]
            progress_bar.progress(ep / tot, text=f"Epoch {ep}/{tot}")
            status_text.info(
                f"Epoch {ep}/{tot} — "
                f"Train Loss: {info['train_loss']:.4f}, Train Acc: {info['train_acc']:.2%} | "
                f"Val Loss: {info['val_loss']:.4f}, Val Acc: {info['val_acc']:.2%}"
            )

        try:
            with st.spinner("Training model…"):
                result = train_model(
                    dataset_mode=dataset_mode,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    learning_rate=float(lr),
                    pretrained=pretrained,
                    freeze_backbone=freeze_backbone,
                    checkpoint_name=ckpt_name.strip() or None,
                    progress_callback=_on_epoch,
                )
            st.session_state["last_training_result"] = result
            progress_bar.progress(1.0, text="Training Complete!")
            st.success(
                f"✅ Training finished! Best Val Accuracy: **{result['best_val_acc']:.2%}**  \n"
                f"Saved checkpoint: `{Path(result['checkpoint_path']).name}`"
            )
        except Exception as e:
            progress_bar.empty()
            st.error(f"❌ Training failed: {e}")

    # ── Training Results ─────────────────────────────────────
    last_res = st.session_state.get("last_training_result")
    if last_res:
        st.divider()
        st.subheader("📈 Training & Validation Curves")
        fig = _plot_training_history(last_res["history"])
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ── Saved Checkpoints ────────────────────────────────────
    st.divider()
    st.subheader("💾 Saved Model Checkpoints")
    models = list_trained_models()
    if models:
        for m in models:
            st.markdown(f"- **{m['name']}** — {m['size_mb']} MB (modified {m['modified']})")
    else:
        st.caption("No checkpoints saved yet.")
