"""Central model loading for DeepShield AI.

The loader is deliberately strict:

* It never substitutes random or heuristic classifiers when trained
  weights are missing - it raises :class:`ModelUnavailableError`.
* Weights may live on disk (``DEEPSHIELD_IMAGE_MODEL_PATH``) or be
  fetched once from ``DEEPSHIELD_IMAGE_MODEL_URL``.
* Checkpoints are validated (keys, tensor shapes) before use so a
  mismatched file fails loudly with an actionable message instead of
  producing garbage scores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from config import settings

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when the detector cannot run because weights are missing/invalid."""


@dataclass(frozen=True)
class DeepfakeModel:
    """A validated deepfake classifier ready for inference."""

    module: nn.Module
    device: str
    backbone: str
    checkpoint_path: Path
    #: Last convolutional feature block, used for Grad-CAM heatmaps.
    gradcam_layer: nn.Module


def _resolve_weights_path() -> Path:
    """Return the configured local weights path, downloading if allowed."""
    path: Path = settings.image_model_path
    if path.is_file():
        return path

    url = settings.image_model_url
    if not url:
        raise ModelUnavailableError(
            f"Model weights not found at '{path}'. "
            "Set DEEPSHIELD_IMAGE_MODEL_PATH to your checkpoint file or "
            "DEEPSHIELD_IMAGE_MODEL_URL to download weights automatically. "
            "See README 'Model Setup' for training instructions."
        )

    logger.info("Downloading model weights from %s", url)
    target_dir = path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        state_dict = torch.hub.load_state_dict_from_url(
            url, model_dir=str(target_dir), file_name=path.name,
            map_location="cpu", progress=False,
        )
        # load_state_dict_from_url returns the deserialized object; persist it
        # locally so subsequent runs do not re-download.
        torch.save(state_dict, path)
    except Exception as exc:  # noqa: BLE001 - surfaced as actionable error
        raise ModelUnavailableError(
            f"Failed to download model weights from '{url}': {exc}"
        ) from exc
    return path


def _load_checkpoint(path: Path) -> dict:
    """Load and structurally validate a checkpoint file."""
    try:
        checkpoint = torch.load(path, map_location="cpu")
    except Exception as exc:  # noqa: BLE001
        raise ModelUnavailableError(
            f"Model checkpoint at '{path}' could not be read ({exc}). "
            "The file may be corrupted."
        ) from exc

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict) or len(checkpoint) == 0:
        raise ModelUnavailableError(
            f"Checkpoint at '{path}' has an unsupported format: expected a "
            "state_dict produced by train.py (see README 'Model Setup')."
        )
    return checkpoint


def build_classifier(backbone: str) -> nn.Module:
    """Instantiate the classifier architecture for *backbone*.

    Kept separate from weight loading so tests can exercise the
    architecture without any checkpoint present.
    """
    from models.image_detector import build_model

    return build_model(backbone)


def load_deepfake_model(device: Optional[str] = None) -> DeepfakeModel:
    """Load the deepfake classifier with strict validation.

    Returns a :class:`DeepfakeModel` on success; raises
    :class:`ModelUnavailableError` whenever genuine trained weights are
    unavailable. This function is safe to cache at application level -
    repeated calls reuse the same in-memory module.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = _resolve_weights_path()
    checkpoint = _load_checkpoint(weights_path)

    stored_backbone = str(checkpoint.get("meta", {}).get("backbone", settings.backbone)) \
        if isinstance(checkpoint.get("meta"), dict) else settings.backbone
    backbone = stored_backbone or settings.backbone

    try:
        model = build_classifier(backbone)
        state = checkpoint.get("state_dict", checkpoint)
        # Strip common wrappers saved by other training loops and keep
        # only tensor entries (drops metadata keys such as "meta").
        state = {
            k.replace("module.", "", 1): v
            for k, v in state.items()
            if isinstance(v, torch.Tensor)
        }
        model.load_state_dict(state, strict=True)
    except ModelUnavailableError:
        raise
    except (RuntimeError, KeyError) as exc:
        raise ModelUnavailableError(
            f"Checkpoint does not match the '{backbone}' architecture: {exc}. "
            "Re-export weights with train.py or select the matching "
            "DEEPSHIELD_BACKBONE."
        ) from exc

    model.to(device)
    model.eval()

    for param in model.parameters():
        param.requires_grad_(False)

    gradcam_layer = _gradcam_target(model)
    logger.info("Loaded deepfake model '%s' from %s on %s",
                backbone, weights_path.name, device)
    return DeepfakeModel(
        module=model,
        device=device,
        backbone=backbone,
        checkpoint_path=weights_path,
        gradcam_layer=gradcam_layer,
    )


def _gradcam_target(model: nn.Module) -> nn.Module:
    """Return the last convolutional feature block used for Grad-CAM."""
    target = getattr(model, "gradcam_layer", None)
    if not isinstance(target, nn.Module):
        raise ModelUnavailableError(
            f"Architecture '{type(model).__name__}' does not expose a "
            "'gradcam_layer' module required for explainability."
        )
    return target
