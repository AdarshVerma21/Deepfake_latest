"""Video-level deepfake detector.

Consumes aligned face crops produced by the preprocessing pipeline and
returns calibrated per-crop manipulation probabilities via batched
inference. Temporal aggregation is intentionally kept out of this class
(see ``analysis.aggregation``) so inference stays pure and testable.
"""

from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np

from config import settings
from models.model_loader import DeepfakeModel
from preprocessing.face_processing import FaceCrop
from preprocessing.image_preprocessing import build_inference_transform
from utils import get_device

logger = logging.getLogger(__name__)


class VideoDeepfakeDetector:
    """Batched face-crop inference engine for video analysis."""

    def __init__(self, model: DeepfakeModel,
                 device: str | None = None) -> None:
        self._model = model.module
        self._model_info = model
        self.device = device or get_device()
        self._transform = build_inference_transform(settings.input_size)

    @property
    def backbone(self) -> str:
        return self._model_info.backbone

    def score_face_crops(self, crops: Sequence[FaceCrop]) -> List[float]:
        """Return the DEEPFAKE probability for every face crop.

        Crops are processed in configured-size batches to bound memory;
        a failure inside a batch marks only that batch's crops as NaN so
        one bad tensor cannot void an entire video's analysis.
        """
        if not crops:
            return []

        import torch
        from PIL import Image

        probabilities: List[float] = []
        batch_size = max(1, settings.inference_batch_size)

        self._model.to(self.device)
        self._model.eval()

        for start in range(0, len(crops), batch_size):
            chunk = crops[start:start + batch_size]
            try:
                pil_images = [Image.fromarray(c.image) for c in chunk]
                tensors = torch.stack([self._transform(img) for img in pil_images])
                tensors = tensors.to(self.device)
                with torch.inference_mode():
                    logits = self._model(tensors)
                    probs = torch.softmax(logits, dim=1)
                fake_probs = probs[:, 1].detach().cpu().numpy()
                probabilities.extend(float(p) for p in fake_probs)
            except Exception as exc:  # noqa: BLE001 - isolate batch failures
                logger.error("Inference failed on batch starting at %d: %s",
                             start, exc)
                probabilities.extend([float("nan")] * len(chunk))

        return probabilities
