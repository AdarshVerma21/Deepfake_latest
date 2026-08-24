"""Shared utilities: upload validation, safe temp-file handling, device selection."""

from __future__ import annotations

import contextlib
import io
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import settings

logger = logging.getLogger(__name__)

#: Characters that are unsafe in uploaded filenames.
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ValidationError(ValueError):
    """Raised when an uploaded file fails validation."""


@dataclass(frozen=True)
class VideoInfo:
    """Metadata extracted from a video container without full decoding."""

    width: int
    height: int
    frame_count: int
    fps: float
    duration_s: float

    @property
    def is_readable(self) -> bool:
        return self.width > 0 and self.height > 0 and self.frame_count > 0


def sanitize_filename(name: str, fallback: str = "upload") -> str:
    """Return a filesystem-safe version of *name*.

    Strips directory components and any character outside
    ``[A-Za-z0-9._-]`` so untrusted names cannot traverse paths.
    """
    base = Path(name or "").name.strip()
    cleaned = _UNSAFE_FILENAME_RE.sub("_", base).lstrip(".")
    return cleaned[:120] or fallback


def validate_extension(filename: str, allowed: tuple[str, ...]) -> str:
    """Validate the file extension against an allow-list.

    Returns the lower-cased extension. Raises :class:`ValidationError`
    for unsupported formats.
    """
    ext = Path(sanitize_filename(filename)).suffix.lower()
    if ext not in allowed:
        raise ValidationError(
            f"Unsupported format '{ext or 'unknown'}'. "
            f"Allowed: {', '.join(allowed)}"
        )
    return ext


def validate_size(file_bytes: bytes, max_bytes: int, media_kind: str) -> None:
    """Enforce the configured maximum upload size."""
    if len(file_bytes) == 0:
        raise ValidationError("The uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise ValidationError(
            f"File is {actual_mb:.1f} MB which exceeds the {limit_mb:.0f} MB "
            f"{media_kind} upload limit."
        )


def decode_image(file_bytes: bytes) -> Image.Image:
    """Decode uploaded bytes into a PIL RGB image.

    Uses Pillow's strict decoding; truncated or forged files raise
    :class:`ValidationError` instead of crashing the app.
    """
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(
            "The file could not be decoded as a valid image. It may be "
            "corrupted or mislabelled."
        ) from exc
    if image.width < 16 or image.height < 16:
        raise ValidationError("Image resolution is too small to analyse (min 16x16).")
    return image.convert("RGB")


def probe_video(path: Path) -> VideoInfo:
    """Open a video with OpenCV and read container metadata.

    Raises :class:`ValidationError` when the file cannot be opened or
    contains no readable frames.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValidationError(
                "The video could not be opened. It may be corrupted, use an "
                "unsupported codec, or not be a real video file."
            )
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        duration = frame_count / fps if fps > 0 else 0.0
    finally:
        capture.release()

    info = VideoInfo(width=width, height=height, frame_count=frame_count,
                     fps=float(fps), duration_s=float(duration))
    if not info.is_readable:
        raise ValidationError(
            "Video metadata is unreadable (no decodable frames found)."
        )
    if duration > settings.max_video_duration_s:
        raise ValidationError(
            f"Video duration ({duration/60:.1f} min) exceeds the "
            f"{settings.max_video_duration_s/60:.0f} min analysis limit."
        )
    return info


@contextlib.contextmanager
def temp_file(data: bytes, suffix: str) -> Iterator[Path]:
    """Write *data* to a secure temporary file and always clean it up.

    The file lives in the platform temp directory with a random name;
    nothing about the original filename is used on disk.
    """
    handle, raw_path = tempfile.mkstemp(suffix=suffix)
    path = Path(raw_path)
    try:
        with open(handle, "wb") as stream:
            stream.write(data)
        yield path
    finally:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def get_device() -> str:
    """Return ``cuda`` when a GPU is available, otherwise ``cpu``."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame to RGB channel order."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def clip_box(box: tuple[int, int, int, int], width: int, height: int,
             margin: int = 0) -> tuple[int, int, int, int]:
    """Expand *box* by *margin* px and clip it to the image bounds."""
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(width - 1, x2 + margin)
    y2 = min(height - 1, y2 + margin)
    return x1, y1, x2, y2


def cleanup_directory(path: Path) -> None:
    """Recursively delete *path*, ignoring missing directories."""
    shutil.rmtree(path, ignore_errors=True)


def format_percent(value: float) -> str:
    """Format a 0..1 probability as a percentage string."""
    return f"{value * 100:.1f}%"
