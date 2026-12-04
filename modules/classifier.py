"""
modules/classifier.py
=====================
MobileNetV2-based Action Classification Model for SAGE-ACT.

Provides:
  - build_model()       : MobileNetV2 with transfer learning for 5 action classes
  - save_checkpoint()   : Save model weights + class labels + metadata (.pth)
  - load_checkpoint()   : Load saved checkpoint for inference or evaluation
  - predict_image()     : Predict action class & probabilities for a single image

STUDENT EXPLANATION:
  MobileNetV2 is a lightweight Convolutional Neural Network (CNN) designed
  for mobile and CPU-friendly vision tasks.
  Using "transfer learning", we take a MobileNetV2 pretrained on ImageNet
  (1.2 million images, 1000 classes), keep its feature-extraction layers,
  and replace only the final linear classification layer with one that
  outputs 5 scores (walking, running, jumping, waving, sitting).
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from config.settings import (
    ACTION_CLASSES,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    CHECKPOINTS_DIR,
)

logger = logging.getLogger(__name__)


def _import_mobilenet_v2():
    """
    Import mobilenet_v2 and its weights enum from torchvision.
    Provides a clear, actionable error if torch/torchvision versions mismatch.
    """
    try:
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        return mobilenet_v2, MobileNet_V2_Weights
    except Exception as e:
        raise RuntimeError(
            "Failed to import torchvision MobileNetV2. This usually means "
            "torch and torchvision versions are mismatched in your Python environment.\n"
            "Fix by running inside a virtual environment:\n"
            "  pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu\n"
            f"Original error: {e}"
        ) from e


def build_model(
    num_classes: int = len(ACTION_CLASSES),
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """
    Build a MobileNetV2 classifier for `num_classes` action classes.

    Parameters
    ----------
    num_classes     : number of output classes (default 5)
    pretrained      : load ImageNet pretrained weights
    freeze_backbone : freeze convolutional feature extractor layers so only
                      the classification head is trained (recommended for
                      small datasets and fast CPU training)
    """
    mobilenet_v2, MobileNet_V2_Weights = _import_mobilenet_v2()

    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    try:
        model = mobilenet_v2(weights=weights)
    except Exception as e:
        if pretrained:
            logger.warning(
                f"Could not download pretrained MobileNetV2 weights ({e}). "
                "Falling back to random initialization."
            )
            model = mobilenet_v2(weights=None)
        else:
            raise

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace final linear layer: MobileNetV2 classifier is Sequential(Dropout, Linear)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def save_checkpoint(
    model: nn.Module,
    class_names: list[str],
    save_path: Path,
    metadata: Optional[dict] = None,
) -> Path:
    """
    Save model weights, class names, and optional metadata to a .pth file.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "architecture": "mobilenet_v2",
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "model_state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, str(save_path))
    logger.info(f"Saved checkpoint to {save_path}")
    return save_path


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    device: str = "cpu",
) -> tuple[nn.Module, list[str], dict]:
    """
    Load a saved MobileNetV2 checkpoint.

    Returns
    -------
    (model, class_names, metadata)
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    payload = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    class_names = payload.get("class_names", ACTION_CLASSES)
    num_classes = payload.get("num_classes", len(class_names))
    metadata = payload.get("metadata", {})

    model = build_model(
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, metadata


def pil_to_tensor(pil_image: Image.Image) -> torch.Tensor:
    """
    Convert a PIL Image into a normalized (1, 3, H, W) float32 tensor
    compatible with MobileNetV2.
    """
    rgb = pil_image.convert("RGB").resize((IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.asarray(NORMALIZE_MEAN, dtype=np.float32)
    std = np.asarray(NORMALIZE_STD, dtype=np.float32)
    norm = (arr - mean) / std
    # HWC -> CHW -> NCHW
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


def predict_image(
    model: nn.Module,
    image_input: Union[Path, str, Image.Image],
    class_names: list[str] = ACTION_CLASSES,
    device: str = "cpu",
) -> dict:
    """
    Run single-image action classification.

    Returns
    -------
    {
      "predicted_class": str,
      "confidence":      float,
      "probabilities":   {class_name: float},
    }
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            tensor = pil_to_tensor(img)
    elif isinstance(image_input, Image.Image):
        tensor = pil_to_tensor(image_input)
    else:
        raise TypeError("image_input must be a file path or PIL.Image.Image")

    tensor = tensor.to(device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    prob_map = {cls: round(float(p), 4) for cls, p in zip(class_names, probs)}
    best_cls = max(prob_map, key=prob_map.get)

    return {
        "predicted_class": best_cls,
        "confidence": prob_map[best_cls],
        "probabilities": prob_map,
    }
