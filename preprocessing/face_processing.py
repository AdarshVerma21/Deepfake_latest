"""Face region processing: cropping, eye-based alignment, and batch
preparation for classifier inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import cv2
import numpy as np

from config import settings
from models.face_detector import FaceBox


@dataclass(frozen=True)
class FaceCrop:
    """An aligned face crop ready for inference, with provenance."""

    frame_index: int
    face_index: int
    box: FaceBox
    image: np.ndarray  # uint8 RGB, square


@dataclass
class FrameFaceSummary:
    """Per-frame bookkeeping linking faces to their crops."""

    frame_index: int
    boxes: List[FaceBox] = field(default_factory=list)

    @property
    def n_faces(self) -> int:
        return len(self.boxes)


def crop_face(frame_rgb: np.ndarray, box: FaceBox,
              margin: Optional[int] = None) -> np.ndarray:
    """Crop a face region from *frame_rgb* with a configurable margin."""
    margin = settings.face_detection_margin_px if margin is None else margin
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = box.x1, box.y1, box.x2, box.y2
    # Square-ish expansion keeps aspect information for the CNN.
    x1m, y1m = max(0, x1 - margin), max(0, y1 - margin)
    x2m, y2m = min(w, x2 + margin), min(h, y2 + margin)
    if x2m <= x1m or y2m <= y1m:
        raise ValueError("Degenerate face crop requested.")
    return frame_rgb[y1m:y2m, x1m:x2m].copy()


def align_face(face_rgb: np.ndarray,
               left_eye: Optional[tuple[float, float]],
               right_eye: Optional[tuple[float, float]],
               out_size: int) -> np.ndarray:
    """Rotate a cropped face so the eyes sit level, then resize.

    When landmarks are unavailable the crop is simply resized.
    """
    if left_eye is None or right_eye is None:
        return cv2.resize(face_rgb, (out_size, out_size),
                          interpolation=cv2.INTER_LINEAR)

    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = float(np.degrees(np.arctan2(dy, dx)))
    centre = (face_rgb.shape[1] / 2.0, face_rgb.shape[0] / 2.0)
    rotation = cv2.getRotationMatrix2D(centre, angle, scale=1.0)
    rotated = cv2.warpAffine(
        face_rgb, rotation, (face_rgb.shape[1], face_rgb.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
    )
    return cv2.resize(rotated, (out_size, out_size),
                      interpolation=cv2.INTER_LINEAR)


def prepare_face_crops(
    frames: Sequence[Tuple[int, np.ndarray]],
    detections: Sequence[Sequence[FaceBox]],
) -> Tuple[List[FaceCrop], List[FrameFaceSummary]]:
    """Crop and align every detected face across sampled frames.

    Args:
        frames: ``(frame_index, RGB array)`` pairs from sampling.
        detections: Per-frame :class:`FaceBox` lists (same order).

    Returns:
        Flat list of aligned :class:`FaceCrop` objects plus per-frame
        summaries for reporting.
    """
    crops: List[FaceCrop] = []
    summaries: List[FrameFaceSummary] = []

    for (frame_idx, frame), boxes in zip(frames, detections):
        summary = FrameFaceSummary(frame_index=frame_idx, boxes=list(boxes))
        for face_idx, box in enumerate(summary.boxes):
            try:
                patch = crop_face(frame, box)
                aligned = align_face(
                    patch, box.left_eye, box.right_eye, settings.input_size
                )
                crops.append(FaceCrop(
                    frame_index=frame_idx,
                    face_index=face_idx,
                    box=box,
                    image=aligned,
                ))
            except ValueError:
                continue  # degenerate crop - skip this face only
        summaries.append(summary)

    return crops, summaries
