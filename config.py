"""Central configuration for DeepShield AI.

All settings can be overridden through environment variables so the same
code base works locally, in CI, and on Streamlit Community Cloud without
hard-coded absolute paths.

Every path is resolved relative to this file's parent directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent


def _env_str(key: str, default: str) -> str:
    """Read a string environment variable with a default fallback."""
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    """Read an integer environment variable, falling back on bad values."""
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    """Read a float environment variable, falling back on bad values."""
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    image_model_path: Path = PROJECT_ROOT / _env_str(
        "DEEPSHIELD_IMAGE_MODEL_PATH", "models/weights/deepshield_image.pt"
    )
    face_model_path: Path = PROJECT_ROOT / _env_str(
        "DEEPSHIELD_FACE_MODEL_PATH", "models/weights"
    )

    # ------------------------------------------------------------------
    # Model behaviour
    # ------------------------------------------------------------------
    #: Optional direct URL to model weights; downloaded once then cached.
    image_model_url: str = _env_str("DEEPSHIELD_IMAGE_MODEL_URL", "")
    #: Network backbone used by the classifier ("xception" or any
    #: torchvision classification model name such as "efficientnet_b0").
    backbone: str = _env_str("DEEPSHIELD_BACKBONE", "xception")
    input_size: int = _env_int("DEEPSHIELD_INPUT_SIZE", 224)

    # ------------------------------------------------------------------
    # Video analysis
    # ------------------------------------------------------------------
    frame_sample_count: int = _env_int("DEEPSHIELD_FRAME_SAMPLE_COUNT", 32)
    max_video_duration_s: float = _env_float("DEEPSHIELD_MAX_VIDEO_DURATION_S", 600.0)
    min_video_frames: int = _env_int("DEEPSHIELD_MIN_VIDEO_FRAMES", 1)
    inference_batch_size: int = _env_int("DEEPSHIELD_BATCH_SIZE", 16)

    # ------------------------------------------------------------------
    # Upload validation limits
    # ------------------------------------------------------------------
    max_image_size_mb: float = _env_float("DEEPSHIELD_MAX_IMAGE_SIZE_MB", 20.0)
    max_video_size_mb: float = _env_float("DEEPSHIELD_MAX_VIDEO_SIZE_MB", 200.0)
    allowed_image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    allowed_video_extensions: tuple[str, ...] = (
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".webm",
    )

    # ------------------------------------------------------------------
    # Classification thresholds (probabilistic detector - never forced)
    # ------------------------------------------------------------------
    real_threshold: float = _env_float("DEEPSHIELD_REAL_THRESHOLD", 0.30)
    deepfake_threshold: float = _env_float("DEEPSHIELD_DEEPFAKE_THRESHOLD", 0.70)

    # ------------------------------------------------------------------
    # Face detection / preprocessing
    # ------------------------------------------------------------------
    face_detection_margin_px: int = _env_int("DEEPSHIELD_FACE_MARGIN_PX", 24)
    min_face_size_px: int = _env_int("DEEPSHIELD_MIN_FACE_SIZE_PX", 48)
    max_faces_per_frame: int = _env_int("DEEPSHIELD_MAX_FACES_PER_FRAME", 5)

    @property
    def max_image_size_bytes(self) -> int:
        return int(self.max_image_size_mb * 1024 * 1024)

    @property
    def max_video_size_bytes(self) -> int:
        return int(self.max_video_size_mb * 1024 * 1024)

    def classify(self, probability: float) -> str:
        """Map a manipulation probability to a discrete result label.

        Probabilities between the two thresholds are reported as
        ``UNCERTAIN`` rather than being forced into a binary class.
        """
        if probability >= self.deepfake_threshold:
            return "DEEPFAKE"
        if probability <= self.real_threshold:
            return "REAL"
        return "UNCERTAIN"


#: Shared singleton used across the application.
settings = Settings()

#: Frame-sampling presets offered in the UI (label -> number of frames).
FRAME_PRESETS: dict[str, int] = {
    "Fast (16 frames)": 16,
    "Balanced (32 frames)": 32,
    "Detailed (64 frames)": 64,
}
