"""End-to-end deepfake analysis pipeline for still images.

Orchestrates validation -> decoding -> face detection -> alignment ->
model inference -> aggregation -> explainability, returning a fully
populated :class:`ImageAnalysisResult`. The pipeline never raises on
bad input; failures are encoded in ``status`` / ``message`` so the UI
can present actionable feedback instead of stack traces.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from analysis.aggregation import (
    aggregate_multi_face_score,
    confidence_from_probability,
)
from config import settings
from models.face_detector import FaceDetector
from models.image_detector import ImageDeepfakeDetector
from models.model_loader import DeepfakeModel
from preprocessing.face_processing import prepare_face_crops
from utils import (
    ValidationError,
    decode_image,
    sanitize_filename,
    validate_extension,
    validate_size,
)

logger = logging.getLogger(__name__)

#: Status codes surfaced to the UI layer.
STATUS_SUCCESS = "SUCCESS"
STATUS_NO_FACE = "NO_FACE"
STATUS_MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
STATUS_VALIDATION_ERROR = "VALIDATION_ERROR"
STATUS_ERROR = "ERROR"

NO_FACE_MESSAGE = (
    "No detectable face found.\n\n"
    "The system cannot reliably perform facial deepfake analysis."
)


@dataclass
class ImageAnalysisResult:
    """Everything the UI/report generator needs about one image."""

    file_name: str
    media_type: str = "image"
    status: str = STATUS_ERROR
    message: str = ""
    prediction: Optional[str] = None          # REAL / DEEPFAKE / UNCERTAIN
    manipulation_probability: Optional[float] = None
    confidence: Optional[float] = None
    faces_detected: int = 0
    face_results: List[Dict[str, Any]] = field(default_factory=list)
    annotated_image: Optional[Image.Image] = None   # boxes drawn on upload
    gradcam_overlay: Optional[Image.Image] = None   # heatmap composite
    suspicious_regions: List[str] = field(default_factory=list)
    technical: Dict[str, Any] = field(default_factory=dict)
    analyzed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def ok(self) -> bool:
        return self.status == STATUS_SUCCESS


def _project_heatmap_on_original(heatmap_img: Image.Image,
                                 box, original: Image.Image) -> Image.Image:
    """Composite a face-level Grad-CAM overlay back onto the full image."""
    canvas = original.convert("RGBA").copy()
    region = heatmap_img.resize((max(1, box.width), max(1, box.height)),
                                Image.BILINEAR).convert("RGBA")
    canvas.alpha_composite(region, (int(box.x1), int(box.y1)))
    return canvas.convert("RGB")


def _annotate_boxes(image: Image.Image,
                    boxes_with_probs: List[tuple]) -> Image.Image:
    """Draw detection boxes and per-face probabilities on a copy."""
    draw_layer = image.copy()
    from PIL import ImageDraw

    draw = ImageDraw.Draw(draw_layer)
    width = max(2, draw_layer.width // 300)
    for idx, (box, prob) in enumerate(boxes_with_probs, start=1):
        draw.rectangle([box.x1, box.y1, box.x2, box.y2],
                       outline=(220, 38, 38), width=width)
        label = f"Face {idx}: {prob * 100:.1f}%"
        ty = max(0, box.y1 - width * 12)
        draw.text((box.x1, ty), label, fill=(255, 255, 255))
    return draw_layer


def analyze_image(
    file_bytes: bytes,
    filename: str,
    model: Optional[DeepfakeModel],
    model_unavailable_reason: Optional[str],
    face_detector: FaceDetector,
) -> ImageAnalysisResult:
    """Analyse an uploaded image and return a structured result."""
    safe_name = sanitize_filename(filename)

    # ---------------- validation ----------------
    try:
        validate_extension(safe_name, settings.allowed_image_extensions)
        validate_size(file_bytes, settings.max_image_size_bytes, "image")
        pil_image = decode_image(file_bytes)
    except ValidationError as exc:
        return ImageAnalysisResult(
            file_name=safe_name,
            status=STATUS_VALIDATION_ERROR,
            message=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - never crash on bad uploads
        logger.exception("Unexpected image validation failure")
        return ImageAnalysisResult(
            file_name=safe_name,
            status=STATUS_ERROR,
            message="The uploaded file could not be processed.",
        )

    base_result = ImageAnalysisResult(
        file_name=safe_name,
        technical={
            "original_size": list(pil_image.size),
            "backbone": model.backbone if model else None,
            "device": model.device if model else None,
        },
    )

    # ---------------- model availability ----------------
    if model is None:
        return ImageAnalysisResult(
            file_name=safe_name,
            status=STATUS_MODEL_UNAVAILABLE,
            message=(
                "Model unavailable.\n\n"
                "Please configure the model weights before running "
                "production inference."
                + (f"\n\nDetails: {model_unavailable_reason}"
                   if model_unavailable_reason else "")
            ),
            technical=base_result.technical,
        )

    if not face_detector.available:
        return ImageAnalysisResult(
            file_name=safe_name,
            status=STATUS_ERROR,
            message=(
                "No face detector backend could be initialised. "
                "Install 'facenet-pytorch' or ensure OpenCV cascades are "
                "present."
            ),
            technical=base_result.technical,
        )

    try:
        frame_rgb = np.asarray(pil_image)
        boxes = face_detector.detect(frame_rgb)

        if not boxes:
            return ImageAnalysisResult(
                file_name=safe_name,
                status=STATUS_NO_FACE,
                message=NO_FACE_MESSAGE,
                technical={
                    **base_result.technical,
                    "face_backend": face_detector.backend,
                },
            )

        crops, summaries = prepare_face_crops([(0, frame_rgb)], [boxes])
        if not crops:
            return ImageAnalysisResult(
                file_name=safe_name,
                status=STATUS_NO_FACE,
                message=NO_FACE_MESSAGE,
                technical={
                    **base_result.technical,
                    "face_backend": face_detector.backend,
                    "faces_detected": len(boxes),
                },
            )

        detector = ImageDeepfakeDetector(model)
        probs = detector.predict_images(
            [Image.fromarray(c.image) for c in crops]
        ).tolist()

        final_prob, n_valid = aggregate_multi_face_score(probs)
        if not np.isfinite(final_prob):
            raise RuntimeError("all face crops failed inference")

        prediction = settings.classify(final_prob)
        confidence = confidence_from_probability(final_prob)

        face_results = [
            {
                "label": f"Face {i + 1}",
                "probability": float(p),
                "box": [crops[i].box.x1, crops[i].box.y1,
                        crops[i].box.x2, crops[i].box.y2],
                "detection_probability": float(crops[i].box.probability),
            }
            for i, p in enumerate(probs)
        ]

        annotated = _annotate_boxes(
            pil_image, [(c.box, probs[i]) for i, c in enumerate(crops)]
        )

        # Explainability: Grad-CAM over the highest-risk face.
        from visualization.heatmap import (
            generate_gradcam_overlay,
            top_suspicious_regions,
        )

        riskiest = int(np.nanargmax(np.asarray(probs)))
        heatmap = generate_gradcam_overlay(model, Image.fromarray(crops[riskiest].image))
        overlay = _project_heatmap_on_original(
            heatmap, crops[riskiest].box, pil_image
        )
        regions = top_suspicious_regions(heatmap)

        return ImageAnalysisResult(
            file_name=safe_name,
            status=STATUS_SUCCESS,
            message="Analysis complete.",
            prediction=prediction,
            manipulation_probability=float(final_prob),
            confidence=float(confidence),
            faces_detected=len(crops),
            face_results=face_results,
            annotated_image=annotated,
            gradcam_overlay=overlay,
            suspicious_regions=regions,
            technical={
                **base_result.technical,
                "face_backend": face_detector.backend,
                "faces_analyzed": len(crops),
                "faces_valid_scores": n_valid,
                "per_face_probability": [
                    round(float(p), 4) for p in probs
                ],
                "input_size": settings.input_size,
                "thresholds": {
                    "real": settings.real_threshold,
                    "deepfake": settings.deepfake_threshold,
                },
            },
        )

    except Exception as exc:  # noqa: BLE001 - inference must not kill the UI
        logger.exception("Image inference failed")
        return ImageAnalysisResult(
            file_name=safe_name,
            status=STATUS_ERROR,
            message="Inference failed while processing this image.",
            technical={**base_result.technical, "error_class": type(exc).__name__},
        )
