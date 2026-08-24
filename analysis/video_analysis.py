"""End-to-end deepfake analysis pipeline for videos.

Implements the required pipeline:

    validate -> read metadata -> sample frames -> detect faces ->
    crop & align -> batched inference -> per-frame scores ->
    temporal aggregation -> video-level verdict

Only sampled frames are held in memory (plus small thumbnails for the
gallery); the video file itself is never fully loaded.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from analysis.aggregation import (
    aggregate_video_score,
    confidence_from_probability,
)
from analysis.image_analysis import (
    STATUS_ERROR,
    STATUS_MODEL_UNAVAILABLE,
    STATUS_NO_FACE,
    STATUS_SUCCESS,
    STATUS_VALIDATION_ERROR,
    _annotate_boxes,
)
from config import settings
from models.face_detector import FaceDetector
from models.model_loader import DeepfakeModel
from models.video_detector import VideoDeepfakeDetector
from preprocessing.face_processing import prepare_face_crops
from preprocessing.video_preprocessing import (
    get_video_thumbnail,
    read_sampled_frames,
    sample_frame_indices,
)
from utils import (
    ValidationError,
    bgr_to_rgb,
    probe_video,
    sanitize_filename,
    temp_file,
    validate_extension,
    validate_size,
)

logger = logging.getLogger(__name__)

NO_FACE_MESSAGE = (
    "No detectable face found.\n\n"
    "The system cannot reliably perform facial deepfake analysis."
)

#: Max thumbnails kept for the UI gallery (downscaled, JPEG-encoded).
_MAX_GALLERY_FRAMES = 24
_THUMBNAIL_WIDTH = 320


@dataclass
class FrameRecord:
    """One sampled frame with its score and gallery thumbnail."""

    frame_number: int
    timestamp_s: float
    probability: float          # NaN when inference failed for this frame
    n_faces: int

    @property
    def suspicious(self) -> bool:
        return bool(np.isfinite(self.probability)
                    and self.probability >= settings.deepfake_threshold)


@dataclass
class VideoAnalysisResult:
    """Everything the UI/report generator needs about one video."""

    file_name: str
    media_type: str = "video"
    status: str = STATUS_ERROR
    message: str = ""
    prediction: Optional[str] = None
    manipulation_probability: Optional[float] = None
    confidence: Optional[float] = None

    frames_analyzed: int = 0
    frames_sampled: int = 0
    faces_detected: int = 0
    suspicious_frames: List[int] = field(default_factory=list)

    avg_probability: Optional[float] = None
    median_probability: Optional[float] = None
    max_probability: Optional[float] = None
    min_probability: Optional[float] = None
    suspicious_frame_fraction: Optional[float] = None

    frame_records: List[FrameRecord] = field(default_factory=list)
    gallery: List[Tuple[int, Image.Image]] = field(default_factory=list)
    thumbnail: Optional[Image.Image] = None

    technical: Dict[str, Any] = field(default_factory=dict)
    analyzed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def ok(self) -> bool:
        return self.status == STATUS_SUCCESS


def _downscale(frame_rgb: np.ndarray) -> Image.Image:
    """Downscale a frame for memory-safe gallery storage."""
    img = Image.fromarray(frame_rgb)
    if img.width > _THUMBNAIL_WIDTH * 2:
        scale = (_THUMBNAIL_WIDTH * 2) / img.width
        img = img.resize((int(img.width * scale), int(img.height * scale)),
                         Image.BILINEAR)
    return img


def analyze_video(
    file_bytes: bytes,
    filename: str,
    model: Optional[DeepfakeModel],
    model_unavailable_reason: Optional[str],
    face_detector: FaceDetector,
    sample_count: Optional[int] = None,
) -> VideoAnalysisResult:
    """Analyse an uploaded video and return a structured result."""
    safe_name = sanitize_filename(filename)

    # ---------------- validation ----------------
    try:
        validate_extension(safe_name, settings.allowed_video_extensions)
        validate_size(file_bytes, settings.max_video_size_bytes, "video")
    except ValidationError as exc:
        return VideoAnalysisResult(file_name=safe_name,
                                   status=STATUS_VALIDATION_ERROR,
                                   message=str(exc))

    base_technical: Dict[str, Any] = {
        "backbone": model.backbone if model else None,
        "device": model.device if model else None,
        "sample_count_requested": sample_count or settings.frame_sample_count,
    }

    if model is None:
        return VideoAnalysisResult(
            file_name=safe_name,
            status=STATUS_MODEL_UNAVAILABLE,
            message=(
                "Model unavailable.\n\n"
                "Please configure the model weights before running "
                "production inference."
                + (f"\n\nDetails: {model_unavailable_reason}"
                   if model_unavailable_reason else "")
            ),
            technical=base_technical,
        )

    if not face_detector.available:
        return VideoAnalysisResult(
            file_name=safe_name,
            status=STATUS_ERROR,
            message=(
                "No face detector backend could be initialised. Install "
                "'facenet-pytorch' or ensure OpenCV cascades are present."
            ),
            technical=base_technical,
        )

    # ---------------- pipeline ----------------
    # Media lives in a temporary file that is always deleted afterwards;
    # nothing is persisted outside this context manager.
    with temp_file(file_bytes, suffix=".video") as vpath:
        return _analyze_video_file(
            vpath, safe_name, model, face_detector, base_technical, sample_count
        )


def _analyze_video_file(
    path, safe_name: str, model: DeepfakeModel, face_detector: FaceDetector,
    base_technical: Dict[str, Any], sample_count: Optional[int],
) -> VideoAnalysisResult:
    """Run the sampling/inference/aggregation stages on a temp file."""
    try:
        info = probe_video(path)
    except ValidationError as exc:
        return VideoAnalysisResult(file_name=safe_name,
                                   status=STATUS_VALIDATION_ERROR,
                                   message=str(exc),
                                   technical=base_technical)

    fps = info.fps if info.fps > 0 else 25.0
    requested = max(1, min(sample_count or settings.frame_sample_count, 128))
    indices = sample_frame_indices(info.frame_count, requested)
    base_technical.update({
        "width": info.width, "height": info.height,
        "fps": round(fps, 3),
        "duration_s": round(info.duration_s, 2),
        "total_frames": info.frame_count,
        "frames_selected": len(indices),
    })

    frames = read_sampled_frames(path, indices)
    if not frames:
        return VideoAnalysisResult(
            file_name=safe_name,
            status=STATUS_VALIDATION_ERROR,
            message="Video decoding failed - no frames could be read.",
            technical={**base_technical, "frames_decoded": 0},
        )

    frames_rgb = [(idx, bgr_to_rgb(f)) for idx, f in frames]

    detections = [face_detector.detect(rgb) for _, rgb in frames_rgb]
    crops, summaries = prepare_face_crops(frames_rgb, detections)

    total_faces = sum(len(d) for d in detections)

    if not crops:
        result = VideoAnalysisResult(
            file_name=safe_name,
            status=STATUS_NO_FACE,
            message=NO_FACE_MESSAGE,
            frames_sampled=len(frames_rgb),
            thumbnail=_safe_thumbnail(path),
            technical={
                **base_technical,
                "face_backend": face_detector.backend,
                "frames_decoded": len(frames_rgb),
                "faces_detected": 0,
            },
        )
        return result

    scorer = VideoDeepfakeDetector(model)
    crop_probs = scorer.score_face_crops(crops)

    # Per-frame score = aggregation over that frame's faces.
    frame_records: List[FrameRecord] = []
    frame_scores: List[float] = []
    cursor = 0
    for summary in summaries:
        k = len(summary.boxes)
        face_slice = crop_probs[cursor:cursor + k]
        cursor += k
        finite = [p for p in face_slice if np.isfinite(p)]
        if finite:
            frame_prob = float(np.nanmax(np.asarray(finite)))
        elif k > 0:
            frame_prob = float("nan")  # every face in this frame failed
        else:
            frame_prob = float("nan")  # no faces -> excluded from stats
        frame_records.append(FrameRecord(
            frame_number=summary.frame_index,
            timestamp_s=round(summary.frame_index / fps, 3),
            probability=frame_prob,
            n_faces=k,
        ))
        if np.isfinite(frame_prob):
            frame_scores.append(frame_prob)

    aggregated = aggregate_video_score(frame_scores)
    if aggregated is None:
        return VideoAnalysisResult(
            file_name=safe_name,
            status=STATUS_ERROR,
            message="Inference failed for every sampled frame.",
            frames_sampled=len(frames_rgb),
            frames_analyzed=0,
            thumbnail=_safe_thumbnail(path),
            technical={**base_technical, "faces_detected": total_faces},
        )

    final_prob, stats = aggregated
    prediction = settings.classify(final_prob)
    confidence = confidence_from_probability(final_prob)
    suspicious = [r.frame_number for r in frame_records if r.suspicious]

    gallery = [
        (idx, _downscale(rgb)) for idx, rgb in frames_rgb[:_MAX_GALLERY_FRAMES]
    ]

    return VideoAnalysisResult(
        file_name=safe_name,
        status=STATUS_SUCCESS,
        message="Analysis complete.",
        prediction=prediction,
        manipulation_probability=float(final_prob),
        confidence=float(confidence),
        frames_analyzed=int(stats.count),
        frames_sampled=len(frames_rgb),
        faces_detected=total_faces,
        suspicious_frames=suspicious,
        avg_probability=float(stats.mean),
        median_probability=float(stats.median),
        max_probability=float(stats.max),
        min_probability=float(stats.min),
        suspicious_frame_fraction=float(stats.suspicious_fraction),
        frame_records=frame_records,
        gallery=gallery,
        thumbnail=_safe_thumbnail(path),
        technical={
            **base_technical,
            "face_backend": face_detector.backend,
            "frames_decoded": len(frames_rgb),
            "faces_detected": total_faces,
            "face_crops_scored": len(crops),
            "valid_frame_scores": int(stats.count),
            "p90_probability": round(float(stats.p90), 4),
            "aggregation": "0.50*mean + 0.30*p90 + 0.20*max",
            "thresholds": {
                "real": settings.real_threshold,
                "deepfake": settings.deepfake_threshold,
            },
            "stats": stats.as_dict(),
        },
    )


def _safe_thumbnail(path) -> Optional[Image.Image]:
    """Best-effort preview frame; never raises."""
    try:
        thumb_bgr = get_video_thumbnail(path)
        return Image.fromarray(bgr_to_rgb(thumb_bgr)) if thumb_bgr is not None else None
    except Exception:  # noqa: BLE001
        return None
