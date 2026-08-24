"""Tests for the video detector: sampling, decoding, temporal pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.aggregation import (
    aggregate_video_score,
    confidence_from_probability,
    suspicious_frame_indices,
)
from config import settings
from preprocessing.video_preprocessing import (
    FrameReader,
    get_video_thumbnail,
    read_sampled_frames,
    sample_frame_indices,
)
from utils import probe_video

from tests.conftest import make_test_video


# ---------------------------------------------------------------------------
# Frame sampling
# ---------------------------------------------------------------------------
def test_sampling_returns_requested_count():
    idx = sample_frame_indices(total_frames=1000, sample_count=32)
    assert len(idx) == 32
    assert idx == sorted(set(idx))
    assert idx[0] == 0 and idx[-1] <= 999


def test_sampling_short_video_never_exceeds_frames():
    idx = sample_frame_indices(total_frames=10, sample_count=64)
    assert len(idx) == 10
    assert max(idx) == 9


def test_sampling_single_frame_video():
    assert sample_frame_indices(1, 16) == [0]
    assert sample_frame_indices(0, 16) == []


def test_sampling_with_trim():
    idx = sample_frame_indices(100, 8, skip_intro_ratio=0.1,
                               skip_outro_ratio=0.1)
    assert min(idx) >= 10 and max(idx) < 90


# ---------------------------------------------------------------------------
# Video validation / decoding on synthetic media
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("videos") / "synthetic.mp4"
    if not make_test_video(path):
        pytest.skip("OpenCV could not encode MP4 in this environment")
    return path


def test_probe_video_metadata(synthetic_video):
    info = probe_video(synthetic_video)
    assert info.width == 96 and info.height == 96
    assert info.frame_count >= 48
    assert info.fps > 0
    assert info.is_readable


def test_probe_video_rejects_garbage(tmp_path):
    from utils import ValidationError

    bad = tmp_path / "fake.mp4"
    bad.write_bytes(b"not really a video")
    with pytest.raises(ValidationError):
        probe_video(bad)


def test_read_sampled_frames(synthetic_video):
    wanted = sample_frame_indices(probe_video(synthetic_video).frame_count, 8)
    frames = read_sampled_frames(synthetic_video, wanted)
    assert len(frames) == 8
    indices = [i for i, _ in frames]
    assert indices == sorted(wanted)
    for _, frame in frames:
        assert frame.shape == (96, 96, 3)


def test_frame_reader_lazy_iteration(synthetic_video):
    seen = 0
    with FrameReader(synthetic_video) as reader:
        for idx, frame in reader:
            assert frame.shape == (96, 96, 3)
            assert idx == seen
            seen += 1
            if seen >= 5:
                break
    assert seen == 5


def test_video_thumbnail(synthetic_video):
    thumb = get_video_thumbnail(synthetic_video)
    assert thumb is not None and thumb.ndim == 3


# ---------------------------------------------------------------------------
# Temporal aggregation strategy
# ---------------------------------------------------------------------------
def test_aggregate_video_score_formula():
    scores = [0.1] * 6 + [0.9] * 4          # 60% real, 40% deepfake frames
    final, stats = aggregate_video_score(scores)
    mean = np.mean(scores)
    p90 = np.percentile(scores, 90)
    expected = 0.5 * mean + 0.3 * p90 + 0.2 * max(scores)
    assert abs(final - expected) < 1e-9
    assert stats.count == 10
    assert stats.max == 0.9
    assert stats.suspicious_fraction == 0.4


def test_aggregate_ignores_nan_scores():
    final, stats = aggregate_video_score([0.2, float("nan"), 0.4])
    assert stats.count == 2
    assert np.isfinite(final)


def test_aggregate_all_nan_returns_none():
    assert aggregate_video_score([float("nan")] * 5) is None
    assert aggregate_video_score([]) is None


def test_suspicious_frame_indices_threshold():
    frames = [0, 5, 10, 15]
    scores = [0.2, 0.95, 0.5, 0.71]
    flagged = suspicious_frame_indices(scores, frames)
    assert flagged == [5, 15]


def test_confidence_mapping_matches_verdict_semantics():
    # confidence = max(p, 1-p): decisive evidence scores high.
    assert confidence_from_probability(0.95) > confidence_from_probability(0.72)
    assert abs(confidence_from_probability(0.92) - 0.92) < 1e-9
    # Inside the uncertain band confidence honestly stays low (~50-70%).
    mid_conf = confidence_from_probability(0.50)
    assert 0.5 <= mid_conf < 0.75
    assert abs(confidence_from_probability(0.08) - 0.92) < 1e-9


# ---------------------------------------------------------------------------
# Full video pipeline (mechanics)
# ---------------------------------------------------------------------------
def _mp4_bytes(path: Path) -> bytes:
    return path.read_bytes()


def test_analyze_video_without_model_reports_unavailable(synthetic_video):
    from analysis.video_analysis import STATUS_MODEL_UNAVAILABLE, analyze_video

    result = analyze_video(
        file_bytes=_mp4_bytes(synthetic_video),
        filename="clip.mp4",
        model=None,
        model_unavailable_reason="weights missing in test",
        face_detector=None,
    )
    assert result.status == STATUS_MODEL_UNAVAILABLE


def test_analyze_video_noise_has_no_faces(synthetic_video, random_checkpoint,
                                          haar_face_detector):
    """Noise video must yield NO_FACE - never a fabricated verdict."""
    from analysis.video_analysis import STATUS_NO_FACE, analyze_video
    from models.model_loader import load_deepfake_model

    model = load_deepfake_model(device="cpu")
    result = analyze_video(
        file_bytes=_mp4_bytes(synthetic_video),
        filename="clip.mp4",
        model=model,
        model_unavailable_reason=None,
        face_detector=haar_face_detector,
        sample_count=4,
    )
    assert result.status == STATUS_NO_FACE
    assert "cannot reliably perform facial deepfake analysis" in result.message
    assert result.prediction is None


def test_analyze_video_rejects_bad_upload(random_checkpoint,
                                          haar_face_detector):
    from analysis.video_analysis import STATUS_VALIDATION_ERROR, analyze_video

    result = analyze_video(
        file_bytes=b"garbage",
        filename="clip.exe",
        model=None,
        model_unavailable_reason=None,
        face_detector=haar_face_detector,
    )
    assert result.status == STATUS_VALIDATION_ERROR


def test_temp_files_deleted_after_analysis(synthetic_video, random_checkpoint,
                                           haar_face_detector, monkeypatch):
    """The pipeline must always delete its temporary media files."""
    import contextlib
    import tempfile

    import analysis.video_analysis as va

    created: list[Path] = []

    @contextlib.contextmanager
    def tracking_temp_file(data, suffix):
        # Mirror utils.temp_file but record every created path.
        handle, raw_path = tempfile.mkstemp(suffix=suffix)
        path = Path(raw_path)
        created.append(path)
        try:
            with open(handle, "wb") as stream:
                stream.write(data)
            yield path
        finally:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)

    monkeypatch.setattr(va, "temp_file", tracking_temp_file)

    from analysis.video_analysis import analyze_video
    from models.model_loader import load_deepfake_model

    analyze_video(
        file_bytes=_mp4_bytes(synthetic_video),
        filename="clip.mp4",
        model=load_deepfake_model(device="cpu"),
        model_unavailable_reason=None,
        face_detector=haar_face_detector,
        sample_count=2,
    )
    assert created, "pipeline did not create a temp file"
    assert all(not p.exists() for p in created), "temporary files leaked"


# ---------------------------------------------------------------------------
# Report generation round-trip
# ---------------------------------------------------------------------------
def test_report_generation_round_trip(synthetic_video):
    from analysis.video_analysis import VideoAnalysisResult
    from reports.report_generator import (
        DISCLAIMER,
        generate_json_report,
        generate_text_report,
    )

    import json

    result = VideoAnalysisResult(
        file_name="clip.mp4",
        status="SUCCESS",
        prediction="DEEPFAKE",
        manipulation_probability=0.87,
        confidence=0.87,
        frames_analyzed=8,
        faces_detected=8,
        avg_probability=0.8,
        median_probability=0.85,
        max_probability=0.95,
        suspicious_frame_fraction=0.75,
        technical={"backbone": "xception"},
        message="ok",
    )
    txt = generate_text_report(result)
    assert "DeepShield AI Analysis Report" in txt
    assert "DEEPFAKE" in txt and DISCLAIMER in txt
    payload = json.loads(generate_json_report(result))
    assert payload["prediction"] == "DEEPFAKE"
    assert payload["technical"]["backbone"] == "xception"
