"""Face detection and localisation.

Primary backend: MTCNN (facenet-pytorch) - accurate, CPU-friendly,
pretrained weights are fetched once to the torch hub cache (~2 MB).

Fallback backend: OpenCV Haar cascade frontal-face detector - bundled
with opencv-python, requires no download. Used automatically when
MTCNN is unavailable so the pipeline still works offline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from config import settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceBox:
    """A detected face region in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    probability: float
    #: Optional eye landmark centres used for alignment (x, y each).
    left_eye: Optional[tuple[float, float]] = None
    right_eye: Optional[tuple[float, float]] = None

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


class FaceDetector:
    """Multi-backend face detector returning :class:`FaceBox` results."""

    def __init__(self, device: str = "cpu", backend: str = "auto") -> None:
        self.device = device
        self._mtcnn = None
        self._haar = None
        self._active_backend: str = ""

        if backend in ("auto", "mtcnn"):
            self._mtcnn = self._try_init_mtcnn(device)
            if self._mtcnn is not None:
                self._active_backend = "mtcnn"
        if self._mtcnn is None and backend in ("auto", "haar"):
            self._haar = self._init_haar()
            if self._haar is not None:
                self._active_backend = "haar"

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _try_init_mtcnn(device: str):
        """Instantiate MTCNN; returns None when facenet-pytorch is absent."""
        try:
            from facenet_pytorch import MTCNN  # type: ignore[import-untyped]

            return MTCNN(
                device=device,
                select_largest=False,
                post_process=False,
                keep_all=True,
                min_face_size=settings.min_face_size_px,
            )
        except Exception as exc:  # noqa: BLE001 - optional dependency path
            logger.warning("MTCNN unavailable (%s); falling back to Haar.", exc)
            return None

    @staticmethod
    def _init_haar():
        """Load the bundled OpenCV frontal-face cascade."""
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                raise RuntimeError("cascade failed to load")
            return cascade
        except Exception as exc:  # noqa: BLE001
            logger.error("Haar cascade unavailable: %s", exc)
            return None

    @property
    def backend(self) -> str:
        """Name of the active detection backend ('' when none loaded)."""
        return self._active_backend

    @property
    def available(self) -> bool:
        return self._active_backend != ""

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def detect(self, frame_rgb: np.ndarray) -> List[FaceBox]:
        """Detect faces in an RGB uint8 image.

        Returns boxes sorted by area (largest first), limited to
        ``settings.max_faces_per_frame``.
        """
        if not self.available:
            logger.warning("No face detector backend is available.")
            return []

        if self._active_backend == "mtcnn":
            boxes = self._detect_mtcnn(frame_rgb)
        else:
            boxes = self._detect_haar(frame_rgb)

        min_side = settings.min_face_size_px
        boxes = [b for b in boxes
                 if b.width >= min_side and b.height >= min_side]
        boxes.sort(key=lambda b: b.area, reverse=True)
        return boxes[: settings.max_faces_per_frame]

    # ------------------------------------------------------------------
    def _detect_mtcnn(self, frame_rgb: np.ndarray) -> List[FaceBox]:
        assert self._mtcnn is not None
        try:
            batch_boxes, batch_probs, batch_landmarks = self._mtcnn.detect(
                frame_rgb, landmarks=True
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("MTCNN inference failed: %s", exc)
            return []

        results: List[FaceBox] = []
        h, w = frame_rgb.shape[:2]
        for boxes, probs, landmarks in zip(
            batch_boxes or [], batch_probs or [], batch_landmarks or []
        ):
            for box, prob, pts in zip(boxes, probs, landmarks):
                if prob is None or float(prob) < 0.90:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                left_eye = tuple(float(v) for v in pts[0]) if pts is not None else None
                right_eye = tuple(float(v) for v in pts[1]) if pts is not None else None
                results.append(FaceBox(
                    x1=max(0, x1), y1=max(0, y1),
                    x2=min(w - 1, x2), y2=min(h - 1, y2),
                    probability=float(prob),
                    left_eye=left_eye, right_eye=right_eye,
                ))
        return results

    def _detect_haar(self, frame_rgb: np.ndarray) -> List[FaceBox]:
        assert self._haar is not None
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        detections = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        h, w = frame_rgb.shape[:2]
        results: List[FaceBox] = []
        for (x, y, fw, fh) in detections:
            results.append(FaceBox(
                x1=int(x), y1=int(y),
                x2=int(min(x + fw, w - 1)), y2=int(min(y + fh, h - 1)),
                probability=0.90,
            ))
        return results


#: Module-level singleton built lazily by the Streamlit cache layer.
_detector_singleton: Optional[FaceDetector] = None


def get_face_detector(device: str = "cpu") -> FaceDetector:
    """Return a process-wide face detector instance."""
    global _detector_singleton
    if _detector_singleton is None:
        _detector_singleton = FaceDetector(device=device)
    return _detector_singleton
