"""Grad-CAM explainability for the deepfake classifier.

Implements a memory-efficient two-pass Grad-CAM:

1. A no-grad forward pass captures the final convolutional activations.
2. The classifier head is re-run on those activations with gradients
   enabled, so only the tiny head graph is built - never the full
   backbone. This keeps CPU memory low and avoids touching frozen
   model parameters.

The resulting heatmap highlights where the model looked when deciding;
it is *indicative attention*, not proof that any specific region was
manipulated.
"""

from __future__ import annotations

import logging
from typing import List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import settings

logger = logging.getLogger(__name__)

#: Human-readable facial regions mapped onto a grid of the face crop.
_REGIONS = (
    ("Eyes / brow band", (0.20, 0.45), (0.10, 0.90)),
    ("Mouth / chin", (0.55, 0.85), (0.25, 0.75)),
    ("Nose / cheeks", (0.40, 0.60), (0.15, 0.85)),
    ("Facial boundary", None, None),      # outer ring, special-cased
    ("Skin texture", None, None),         # interior remainder
)


def compute_gradcam(model, image: Image.Image,
                    class_index: int = 1) -> tuple[np.ndarray, float]:
    """Compute a Grad-CAM heatmap for *image*.

    Args:
        model: Loaded ``DeepfakeModel`` from ``models.model_loader``.
        image: RGB PIL image (any size; resized to model input).
        class_index: Logit column to explain (1 = DEEPFAKE head).

    Returns:
        ``(heatmap, class_score)`` where heatmap is normalised to
        [0, 1] at the model input resolution.
    """
    net = model.module
    size = settings.input_size
    device = model.device

    from preprocessing.image_preprocessing import build_inference_transform

    tensor = build_inference_transform(size)(
        image.convert("RGB").resize((size, size))
    ).unsqueeze(0).to(device)

    activations: list[torch.Tensor] = []

    def _hook(_module, _inp, out):  # noqa: ANN001
        activations.append(out.detach())

    handle = net.feature_extractor.register_forward_hook(_hook)
    try:
        net.eval()
        with torch.no_grad():
            net(tensor)
    finally:
        handle.remove()

    if not activations:
        raise RuntimeError("Grad-CAM hook captured no activations.")

    acts = activations[0]
    acts.requires_grad_(True)

    pooled = net.pool(acts).flatten(1)
    logits = net.head(pooled)
    score = logits[0, class_index]
    net.zero_grad(set_to_none=True)
    score.backward()

    grads = acts.grad
    if grads is None:
        raise RuntimeError("Grad-CAM gradient pass produced no gradients.")

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1)).squeeze(0)
    cam_np = cam.detach().cpu().numpy()

    peak = float(cam_np.max())
    if peak > 0:
        cam_np = cam_np / peak
    class_prob = float(F.softmax(logits.detach().cpu(), dim=1)[0, class_index])
    return cam_np.astype(np.float32), class_prob


def generate_gradcam_overlay(model, image: Image.Image,
                             alpha: float = 0.45) -> Image.Image:
    """Return the input image with a jet-coloured heatmap blended in."""
    cam, _score = compute_gradcam(model, image)
    rgb = np.asarray(image.convert("RGB").resize(
        (settings.input_size, settings.input_size), Image.BILINEAR))

    heat = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]),
                      interpolation=cv2.INTER_LINEAR)
    heat_uint8 = np.clip(heat * 255, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    blend = (1.0 - alpha) * rgb.astype(np.float32) + alpha * colored_rgb
    return Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))


def _region_energy(heat: np.ndarray,
                   row_range: tuple[float, float] | None,
                   col_range: tuple[float, float] | None) -> float:
    """Mean activation inside a fractional rectangle of the heatmap."""
    h, w = heat.shape
    r0 = int(row_range[0] * h)
    r1 = max(r0 + 1, int(row_range[1] * h))
    c0 = int(col_range[0] * w)
    c1 = max(c0 + 1, int(col_range[1] * w))
    return float(heat[r0:r1, c0:c1].mean())


def top_suspicious_regions(heatmap: np.ndarray | Image.Image,
                           max_regions: int = 4) -> List[str]:
    """Name facial regions where model attention concentrated.

    The mapping between heatmap areas and anatomical names is an
    approximation for display purposes only.
    """
    if isinstance(heatmap, Image.Image):
        heat = np.asarray(heatmap, dtype=np.float32) / 255.0
    else:
        heat = np.asarray(heatmap, dtype=np.float32)

    # Upsample small CAM grids for stable region statistics.
    heat = cv2.resize(heat, (100, 100), interpolation=cv2.INTER_LINEAR)
    border = 0.14

    energies: dict[str, float] = {}
    for name, rows, cols in _REGIONS:
        if name == "Facial boundary":
            mask = np.ones_like(heat, dtype=bool)
            b0r = int(border * heat.shape[0]); b1r = int((1 - border) * heat.shape[0])
            b0c = int(border * heat.shape[1]); b1c = int((1 - border) * heat.shape[1])
            mask[b0r:b1r, b0c:b1c] = False
            energies[name] = float(heat[mask].mean()) if mask.any() else 0.0
        elif name == "Skin texture":
            energies[name] = _region_energy(heat, (border, 1 - border),
                                            (border, 1 - border)) * 0.9
        else:
            energies[name] = _region_energy(heat, rows, cols)

    peak = max(energies.values(), default=0.0)
    if peak <= 0:
        return []
    ranked = sorted(energies.items(), key=lambda kv: kv[1], reverse=True)
    selected = [name for name, energy in ranked
                if energy >= 0.55 * peak][:max_regions]
    logger.debug("Suspicious region energies: %s", energies)
    return selected
