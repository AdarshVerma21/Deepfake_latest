"""Analysis package: end-to-end image/video pipelines and aggregation."""

from analysis.aggregation import (
    ScoreStats,
    aggregate_multi_face_score,
    aggregate_video_score,
    confidence_from_probability,
    summarize_scores,
)

__all__ = [
    "ScoreStats",
    "aggregate_multi_face_score",
    "aggregate_video_score",
    "confidence_from_probability",
    "summarize_scores",
]
