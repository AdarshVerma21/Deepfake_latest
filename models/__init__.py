"""Model package for DeepShield AI.

Exposes the face detector, the deepfake classifier architecture, and a
central loader that never fabricates predictions when trained weights
are unavailable.
"""

from models.model_loader import (
    DeepfakeModel,
    ModelUnavailableError,
    load_deepfake_model,
)
from models.image_detector import build_model
from models.face_detector import FaceDetector
from models.video_detector import VideoDeepfakeDetector

__all__ = [
    "DeepfakeModel",
    "ModelUnavailableError",
    "load_deepfake_model",
    "build_model",
    "FaceDetector",
    "VideoDeepfakeDetector",
]
