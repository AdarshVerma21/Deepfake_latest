"""Score aggregation strategies.

Pure functions over probability arrays - no I/O, no torch - so the
decision logic is trivially unit-testable and documented in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from config import settings


@dataclass(frozen=True)
class ScoreStats:
    """Summary statistics over a set of manipulation probabilities."""

    count: int              # number of valid (non-NaN) scores
    mean: float
    median: float
    max: float
    p90: float
    min: float
    suspicious_fraction: float  # fraction of valid scores >= deepfake threshold

    def as_dict(self) -> dict:
        return {
            "count": self.count,
            "mean": round(self.mean, 4),
            "median": round(self.median, 4),
            "max": round(self.max, 4),
            "p90": round(self.p90, 4),
            "min": round(self.min, 4),
            "suspicious_fraction": round(self.suspicious_fraction, 4),
        }


def clean_scores(scores: Iterable[float]) -> np.ndarray:
    """Drop NaN/Inf entries produced by failed inference batches."""
    arr = np.asarray(list(scores), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return np.clip(finite, 0.0, 1.0)


def summarize_scores(scores: Iterable[float]) -> ScoreStats | None:
    """Compute :class:`ScoreStats`; returns None when nothing is valid."""
    arr = clean_scores(scores)
    if arr.size == 0:
        return None
    threshold = settings.deepfake_threshold
    return ScoreStats(
        count=int(arr.size),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        max=float(np.max(arr)),
        p90=float(np.percentile(arr, 90)),
        min=float(np.min(arr)),
        suspicious_fraction=float(np.mean(arr >= threshold)),
    )


def aggregate_video_score(scores: Iterable[float]) -> tuple[float, ScoreStats] | None:
    """Robust video-level manipulation score from frame-level scores.

    Strategy (documented in README §Detection Pipeline):

    ``final = 0.50 * mean + 0.30 * p90 + 0.20 * max``

    * ``mean`` captures the dominant behaviour across the clip.
    * ``p90`` rewards sustained high-risk segments without letting one
      noisy frame dominate.
    * ``max`` keeps sensitivity to short, localised manipulations.

    Returns ``(final_score, stats)`` or None when no valid scores exist.
    """
    stats = summarize_scores(scores)
    if stats is None:
        return None
    final = 0.50 * stats.mean + 0.30 * stats.p90 + 0.20 * stats.max
    return float(np.clip(final, 0.0, 1.0)), stats


def aggregate_multi_face_score(face_probs: Iterable[float]) -> tuple[float, int]:
    """Aggregate per-face probabilities of one still image or frame.

    Strategy: when several faces appear in one medium, a manipulated
    face matters more than an authentic one, so the maximum carries the
    decision while the mean prevents a single false positive:

    ``final = 0.60 * max + 0.40 * mean``   (single face -> that face)

    Returns ``(final_score, n_valid_faces)``.
    """
    arr = clean_scores(face_probs)
    if arr.size == 0:
        return float("nan"), 0
    if arr.size == 1:
        return float(arr[0]), 1
    final = 0.60 * float(np.max(arr)) + 0.40 * float(np.mean(arr))
    return float(np.clip(final, 0.0, 1.0)), int(arr.size)


def confidence_from_probability(probability: float) -> float:
    """Model confidence for the chosen class label (0..1).

    Universal rule: ``confidence = max(p, 1 - p)`` - the evidence mass
    behind whichever side of 0.5 the detector leans toward.

    * DEEPFAKE at p=0.94 -> 94% confidence.
    * REAL at p=0.08    -> 92% confidence.
    * UNCERTAIN at p=0.51 -> 51% confidence (honestly weak).
    """
    p = min(1.0, max(0.0, float(probability)))
    return max(p, 1.0 - p)


def suspicious_frame_indices(scores: List[float], frames: List[int]) -> List[int]:
    """Frame indices whose score crosses the deepfake threshold."""
    return [f for f, s in zip(frames, scores)
            if np.isfinite(s) and s >= settings.deepfake_threshold]
