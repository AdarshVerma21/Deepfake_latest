"""Tests for the image detector: architecture, loading, inference, Grad-CAM."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from models.image_detector import build_model
from models.model_loader import DeepfakeModel, ModelUnavailableError, load_deepfake_model
from utils import validate_size


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
def test_xception_forward_shape():
    torch.manual_seed(0)
    model = build_model("xception")
    model.eval()
    with torch.inference_mode():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 2)


def test_unknown_backbone_raises():
    with pytest.raises(ValueError, match="Unknown backbone"):
        build_model("not-a-net")


@pytest.mark.parametrize("backbone", ["xception", "efficientnet_b0", "resnet50"])
def test_all_backbones_build_and_expose_gradcam_layer(backbone):
    model = build_model(backbone)
    assert isinstance(model.gradcam_layer, torch.nn.Module)
    assert model.architecture_name


# ---------------------------------------------------------------------------
# Model loading (missing / present weights)
# ---------------------------------------------------------------------------
def test_missing_weights_raise_model_unavailable(tmp_path, monkeypatch):
    from config import settings

    missing = tmp_path / "does_not_exist.pt"
    object.__setattr__(settings, "image_model_path", missing)
    object.__setattr__(settings, "image_model_url", "")
    try:
        with pytest.raises(ModelUnavailableError):
            load_deepfake_model(device="cpu")
    finally:
        object.__setattr__(settings, "image_model_path",
                           settings.project_root / "models/weights/deepshield_image.pt")


def test_checkpoint_loads_into_model(random_checkpoint):
    loaded = load_deepfake_model(device="cpu")
    assert isinstance(loaded, DeepfakeModel)
    assert loaded.backbone == "xception"
    assert not any(p.requires_grad for p in loaded.module.parameters())
    assert isinstance(loaded.gradcam_layer, torch.nn.Module)


def test_corrupt_checkpoint_raises(tmp_path, monkeypatch):
    from config import settings

    bad = tmp_path / "corrupt.pt"
    bad.write_bytes(b"this is not a checkpoint")
    object.__setattr__(settings, "image_model_path", bad)
    object.__setattr__(settings, "image_model_url", "")
    try:
        with pytest.raises(ModelUnavailableError):
            load_deepfake_model(device="cpu")
    finally:
        object.__setattr__(settings, "image_model_path",
                           settings.project_root / "models/weights/deepshield_image.pt")


# ---------------------------------------------------------------------------
# CPU / GPU inference mechanics
# ---------------------------------------------------------------------------
def test_cpu_inference_deterministic(random_checkpoint):
    loaded = load_deepfake_model(device="cpu")
    net = loaded.module.eval()

    torch.manual_seed(99)
    batch = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        p1 = torch.softmax(net(batch), dim=1)
        p2 = torch.softmax(net(batch), dim=1)

    assert torch.allclose(p1, p2)          # deterministic on CPU
    assert torch.isfinite(p1).all()
    assert abs(float(p1.sum()) - 1.0) < 1e-5  # valid probabilities


def test_gpu_inference_if_available(random_checkpoint):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    loaded = load_deepfake_model(device="cuda")
    assert str(next(loaded.module.parameters()).device).startswith("cuda")
    batch = torch.randn(1, 3, 224, 224).to("cuda")
    with torch.inference_mode():
        out = loaded.module(batch)
    assert out.shape == (1, 2)


# ---------------------------------------------------------------------------
# Image pipeline end-to-end (mechanics, not detection quality)
# ---------------------------------------------------------------------------
def _png_bytes(rgb: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_analyze_image_without_model_reports_unavailable(noise_image_rgb):
    from analysis.image_analysis import (
        STATUS_MODEL_UNAVAILABLE,
        analyze_image,
    )

    result = analyze_image(
        file_bytes=_png_bytes(noise_image_rgb),
        filename="photo.png",
        model=None,
        model_unavailable_reason="weights missing in test",
        face_detector=None,  # never reached; guards must trigger first
    )
    assert result.status == STATUS_MODEL_UNAVAILABLE
    assert "Model unavailable" in result.message


def test_analyze_image_no_face_detected(noise_image_rgb, random_checkpoint,
                                        haar_face_detector):
    from analysis.image_analysis import STATUS_NO_FACE, analyze_image
    from models.model_loader import load_deepfake_model

    model = load_deepfake_model(device="cpu")
    result = analyze_image(
        file_bytes=_png_bytes(noise_image_rgb),
        filename="noise.png",
        model=model,
        model_unavailable_reason=None,
        face_detector=haar_face_detector,
    )
    assert result.status == STATUS_NO_FACE
    assert "cannot reliably perform facial deepfake analysis" in result.message
    assert result.prediction is None  # never guesses a verdict


def test_analyze_image_rejects_invalid_inputs(random_checkpoint,
                                              haar_face_detector):
    from analysis.image_analysis import STATUS_VALIDATION_ERROR, analyze_image
    from utils import ValidationError

    # Corrupted bytes carrying an image extension.
    result = analyze_image(
        file_bytes=b"\x00\x01garbage-not-an-image",
        filename="broken.png",
        model=None,
        model_unavailable_reason=None,
        face_detector=haar_face_detector,
    )
    assert result.status == STATUS_VALIDATION_ERROR

    # Disallowed extension.
    result = analyze_image(
        file_bytes=_png_bytes(np.zeros((64, 64, 3), dtype=np.uint8)),
        filename="payload.exe",
        model=None,
        model_unavailable_reason=None,
        face_detector=haar_face_detector,
    )
    assert result.status == STATUS_VALIDATION_ERROR

    # Empty upload is rejected by the size validator.
    with pytest.raises(ValidationError, match="empty"):
        validate_size(b"", max_bytes=1024, media_kind="image")


# ---------------------------------------------------------------------------
# Grad-CAM explainability
# ---------------------------------------------------------------------------
def test_gradcam_produces_normalised_heatmap(random_checkpoint):
    from visualization.heatmap import compute_gradcam

    loaded = load_deepfake_model(device="cpu")
    rng = np.random.default_rng(3)
    img = Image.fromarray(rng.integers(0, 255, (160, 160, 3), dtype=np.uint8))

    cam, score = compute_gradcam(loaded, img)
    assert cam.shape[0] > 0 and cam.shape[1] > 0
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0
    assert np.isfinite(score)


def test_suspicious_regions_mapping(random_checkpoint):
    from visualization.heatmap import top_suspicious_regions

    hot_centre = np.zeros((7, 7), dtype=np.float32)
    hot_centre[2:5, 2:5] = 1.0  # attention in the middle of the face
    regions = top_suspicious_regions(hot_centre)
    assert regions and len(regions) <= 4
    assert all(isinstance(r, str) for r in regions)


def test_multi_face_aggregation_strategy():
    """Documented rule: final = 0.6*max + 0.4*mean for multiple faces."""
    from analysis.aggregation import aggregate_multi_face_score

    score, n = aggregate_multi_face_score([0.82, 0.14, 0.67])
    expected = 0.6 * 0.82 + 0.4 * ((0.82 + 0.14 + 0.67) / 3)
    assert n == 3
    assert abs(score - expected) < 1e-9

    solo, n1 = aggregate_multi_face_score([0.42])
    assert n1 == 1 and abs(solo - 0.42) < 1e-9

    nan_score, n_nan = aggregate_multi_face_score([float("nan")])
    assert n_nan == 0 and np.isnan(nan_score)
