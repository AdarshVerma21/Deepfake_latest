"""Shared pytest fixtures for DeepShield AI tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from models.face_detector import FaceDetector  # noqa: E402


@pytest.fixture(scope="session")
def haar_face_detector() -> FaceDetector:
    """Hermetic face detector that requires no weight downloads."""
    detector = FaceDetector(device="cpu", backend="haar")
    if not detector.available:
        pytest.skip("OpenCV Haar cascade unavailable in this environment.")
    return detector


@pytest.fixture()
def noise_image_rgb() -> np.ndarray:
    """A deterministic pseudo-random RGB image (no realistic faces)."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)


@pytest.fixture()
def random_checkpoint(tmp_path: Path, monkeypatch) -> Path:
    """Persist a randomly-initialised Xception checkpoint.

    Random weights are fine here: these tests verify *mechanics*
    (loading, tensor shapes, determinism), not detection quality - which
    only exists after training on real datasets.
    """
    from models.image_detector import build_model

    torch.manual_seed(1234)
    model = build_model(settings.backbone)
    ckpt_path = tmp_path / "deepshield_test.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "meta": {"backbone": settings.backbone,
                     "classes": ["real", "fake"]},
        },
        ckpt_path,
    )

    # Point the frozen settings singleton at the temporary checkpoint.
    object.__setattr__(settings, "image_model_path", ckpt_path)
    object.__setattr__(settings, "image_model_url", "")
    yield ckpt_path
    # Nothing to clean up: tmp_path is managed by pytest.


def make_test_video(path: Path, frames: int = 48, width: int = 96,
                    height: int = 96, seed: int = 7) -> bool:
    """Write an MP4 of animated noise; returns False when codecs fail.

    Used to exercise pipeline mechanics without shipping binary
    fixtures in the repository.
    """
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 24.0, (width, height))
    if not writer.isOpened():
        return False
    rng = np.random.default_rng(seed)
    try:
        for i in range(frames):
            frame = rng.integers(0, 255, size=(height, width, 3),
                                 dtype=np.uint8)
            # Moving square so temporal sampling has visible structure.
            x = int((i % 24) * (width - 24) / 23)
            frame[10:34, x:x + 24] = (200, 30, 30)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(path))
    ok = capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    capture.release()
    return bool(ok)
