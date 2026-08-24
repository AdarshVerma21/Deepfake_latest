"""Video preprocessing: intelligent frame sampling without loading the
entire file into memory.

Frames are read sequentially (the most codec-reliable strategy) while
only requested indices are retained.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def sample_frame_indices(total_frames: int, sample_count: int,
                         skip_intro_ratio: float = 0.0,
                         skip_outro_ratio: float = 0.0) -> List[int]:
    """Return ``min(sample_count, total)`` uniformly spaced frame indices.

    Spacing includes both endpoints so very short clips are still
    covered end-to-end. Optional intro/outro trimming helps skip
    title cards or black frames in longer videos.
    """
    if total_frames <= 0:
        return []
    count = max(1, min(sample_count, total_frames))
    start = int(total_frames * max(0.0, skip_intro_ratio))
    end = int(total_frames * (1.0 - max(0.0, skip_outro_ratio)))
    if end - start < count:
        start, end = 0, total_frames
    span = end - start
    if span <= 1:
        return [start] * count if span == 0 else [start]
    positions = np.linspace(0, span - 1, num=count)
    return sorted({start + int(round(p)) for p in positions})


def read_sampled_frames(path: Path, indices: Sequence[int]) -> List[Tuple[int, np.ndarray]]:
    """Read specific frames from a video file sequentially.

    Args:
        path: Video file path.
        indices: Sorted frame indices to extract.

    Returns:
        List of ``(index, BGR frame)`` tuples for frames that could be
        decoded. Frames failing to decode are skipped with a warning -
        partial coverage beats crashing on damaged files.
    """
    wanted = sorted(set(int(i) for i in indices))
    if not wanted:
        return []

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        logger.error("Cannot open video %s", path)
        return []

    results: List[Tuple[int, np.ndarray]] = []
    wanted_set = set(wanted)
    next_wanted = iter(wanted)
    current_target = next(next_wanted)
    frame_idx = 0
    consecutive_failures = 0

    try:
        while current_target is not None:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if frame_idx in wanted_set:
                results.append((frame_idx, frame))
                consecutive_failures = 0
                current_target = None
                for nxt in next_wanted:
                    current_target = nxt
                    break
            elif frame_idx > current_target:
                # Seeked past target (shouldn't happen with sequential read).
                for nxt in next_wanted:
                    if nxt > frame_idx:
                        current_target = nxt
                        break
            frame_idx += 1
    finally:
        capture.release()

    missing = len(wanted) - len(results)
    if missing > 0:
        logger.warning("Only %d/%d sampled frames decoded (%d unreadable).",
                       len(results), len(wanted), missing)
    return results


def get_video_thumbnail(path: Path, position_ratio: float = 0.1) -> np.ndarray | None:
    """Grab one BGR frame near the start of the video for previews."""
    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        target = int(total * position_ratio) if total > 0 else 0
        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = capture.read()
        if not ok and total > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        return frame if ok else None
    finally:
        capture.release()


class FrameReader:
    """Sequential reader yielding frames lazily to bound memory usage."""

    def __init__(self, path: Path) -> None:
        self._capture = cv2.VideoCapture(str(path))
        self._index = -1
        self.is_open = self._capture.isOpened()

    def __iter__(self) -> "FrameReader":
        return self

    def __next__(self) -> Tuple[int, np.ndarray]:
        if not self.is_open:
            raise StopIteration
        ok, frame = self._capture.read()
        if not ok or frame is None:
            self.close()
            raise StopIteration
        self._index += 1
        return self._index, frame

    def close(self) -> None:
        if self._capture is not None and self._capture.isOpened():
            self._capture.release()

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
