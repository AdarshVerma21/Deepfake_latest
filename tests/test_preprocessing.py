"""Tests for preprocessing utilities: images, filenames, face crops."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from models.face_detector import FaceBox
from preprocessing.face_processing import align_face, crop_face, prepare_face_crops
from preprocessing.image_preprocessing import (
    arrays_to_tensor,
    build_inference_transform,
    prepare_image,
)
from utils import (
    ValidationError,
    decode_image,
    sanitize_filename,
    validate_extension,
    validate_size,
)


# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------
def test_sanitize_filename_blocks_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\win\\system32\\evil.dll") == "evil.dll"
    assert sanitize_filename("my photo <3>.JPG") != "my photo <3>.JPG"
    assert "/" not in sanitize_filename("a/b/c.png")
    assert sanitize_filename("") == "upload"
    assert sanitize_filename("....") == "upload"


def test_validate_extension():
    assert validate_extension("a.PNG", (".png", ".jpg")) == ".png"
    with pytest.raises(ValidationError):
        validate_extension("movie.gif", (".mp4",))
    with pytest.raises(ValidationError):
        validate_extension("noext", (".png",))


def test_validate_size_limits():
    validate_size(b"x" * 1024, 1024 * 1024, "image")  # ok
    with pytest.raises(ValidationError, match="exceeds"):
        validate_size(b"x" * 11, 10, "image")
    with pytest.raises(ValidationError, match="empty"):
        validate_size(b"", 10, "image")


def test_decode_image_roundtrip_and_corruption():
    buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(buf, "PNG")
    img = decode_image(buf.getvalue())
    assert img.size == (32, 32) and img.mode == "RGB"

    with pytest.raises(ValidationError, match="could not be decoded"):
        decode_image(b"definitely not an image")

    tiny = Image.new("RGB", (8, 8))
    tbuf = io.BytesIO()
    tiny.save(tbuf, "PNG")
    with pytest.raises(ValidationError, match="too small"):
        decode_image(tbuf.getvalue())


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------
def test_prepare_image_resizes_to_input_size():
    img = Image.new("RGB", (640, 480), (120, 30, 90))
    prepared = prepare_image(img, input_size=224)
    assert prepared.image.size == (224, 224)
    assert prepared.original_size == (640, 480)


def test_inference_transform_output_shape_and_range():
    transform = build_inference_transform(input_size=64)
    tensor = transform(Image.new("RGB", (100, 80)))
    assert tuple(tensor.shape) == (3, 64, 64)
    # Normalised values stay within a sane range.
    assert float(tensor.min()) > -4 and float(tensor.max()) < 4


def test_arrays_to_tensor_batches():
    rng = np.random.default_rng(1)
    arrs = [rng.integers(0, 255, (48, 48, 3), dtype=np.uint8) for _ in range(3)]
    batch = arrays_to_tensor(arrs)
    assert tuple(batch.shape) == (3, 3, 224, 224)


# ---------------------------------------------------------------------------
# Face cropping / alignment
# ---------------------------------------------------------------------------
def _box(x1, y1, x2, y2, prob=0.99):
    return FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, probability=prob)


def test_crop_face_with_margin_clips_to_bounds():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    patch = crop_face(frame, _box(10, 10, 50, 50), margin=20)
    # 10-20=0 .. 50+20=70 -> 70x70 patch.
    assert patch.shape[:2] == (70, 70)

    patch_edge = crop_face(frame, _box(0, 0, 40, 40), margin=15)
    assert patch_edge.shape[:2] == (55, 55)


def test_crop_face_rejects_degenerate_box():
    with pytest.raises(ValueError):
        crop_face(np.zeros((50, 50, 3), dtype=np.uint8),
                  _box(49, 49, 49, 49), margin=0)


def test_align_face_without_landmarks_resizes():
    patch = np.full((60, 80, 3), 128, dtype=np.uint8)
    out = align_face(patch, None, None, out_size=112)
    assert out.shape[:2] == (112, 112)


def test_align_face_rotates_by_eye_angle():
    # Eyes tilted ~45 degrees: output must still be the requested square.
    patch = np.full((100, 100, 3), 10, dtype=np.uint8)
    out = align_face(patch, (20.0, 20.0), (70.0, 70.0), out_size=112)
    assert out.shape[:2] == (112, 112)
    assert out.std() >= 0  # finite pixels


def test_prepare_face_crops_links_faces_to_frames():
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    boxes = [_box(10, 10, 60, 60), _box(100, 100, 160, 160)]
    crops, summaries = prepare_face_crops([(3, frame)], [boxes])

    assert len(summaries) == 1 and summaries[0].n_faces == 2
    assert [c.face_index for c in crops] == [0, 1]
    assert all(c.frame_index == 3 for c in crops)
    assert all(c.image.shape[0] == 224 for c in crops)
