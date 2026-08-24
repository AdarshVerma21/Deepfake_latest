"""DeepShield AI - Streamlit application entry point.

Run with::

    streamlit run app.py

The module wires the navigation UI to the analysis pipelines and keeps
all expensive resources (models, face detectors) in Streamlit caches so
they are loaded once per process.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from analysis.image_analysis import (
    STATUS_MODEL_UNAVAILABLE,
    STATUS_NO_FACE,
    STATUS_SUCCESS,
    STATUS_VALIDATION_ERROR,
    ImageAnalysisResult,
    analyze_image,
)
from analysis.video_analysis import (
    VideoAnalysisResult,
    analyze_video,
)
from config import FRAME_PRESETS, settings
from models import ModelUnavailableError, load_deepfake_model
from models.face_detector import get_face_detector
from reports.report_generator import (
    generate_json_report,
    generate_text_report,
)
from utils import format_percent, get_device
from visualization.charts import frame_probability_chart, probability_histogram
from visualization.ui import (
    disclaimer,
    hero,
    inject_css,
    privacy_notice,
    render_face_rows,
    render_verdict_card,
)

logging.basicConfig(level=logging.INFO)

APP_ROOT = Path(__file__).resolve().parent
PAGES = ("Home", "Image Detection", "Video Detection", "Analysis History", "About")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading deepfake detection model...")
def cached_model():
    """Load the classifier once; return (model_or_None, failure_reason)."""
    device = get_device()
    try:
        model = load_deepfake_model(device=device)
        return model, None
    except ModelUnavailableError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 - surface a friendly banner
        logging.exception("Unexpected model loading failure")
        return None, (
            f"An unexpected error occurred while loading the model: {exc}"
        )


@st.cache_resource(show_spinner="Initialising face detector...")
def cached_face_detector(device: str):
    """Build the face detector once (MTCNN preferred, Haar fallback)."""
    return get_face_detector(device=device)


def _model_banner(reason: str) -> None:
    """Explain - loudly but kindly - that weights are not configured."""
    st.error(
        "**Model unavailable.**\n\n"
        "Please configure the model weights before running production "
        "inference.\n\n"
        f"Details: `{reason}`\n\n"
        "See the README section **Model Setup**: place a trained checkpoint "
        f"at `{settings.image_model_path.name}` under `models/weights/`, or set "
        "`DEEPSHIELD_IMAGE_MODEL_URL` to fetch weights automatically. The "
        "rest of this app (upload validation, face detection pipeline) works "
        "independently of the checkpoint."
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home() -> None:
    hero()
    st.markdown(
        """
        <div class="ds-card">
          <h3>Detect AI-generated and manipulated media.</h3>
          <p style="color:#94a3b8">
            DeepShield AI inspects uploaded images and videos with a deep
            learning forensic pipeline: faces are detected and aligned, then a
            convolutional network trained to recognise manipulation artefacts
            scores every face. Videos are analysed frame-by-frame with temporal
            aggregation instead of a single snapshot.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Upload an image", use_container_width=True):
            st.query_params["page"] = "Image Detection"
            st.rerun()
    with c2:
        if st.button("Upload a video", use_container_width=True):
            st.query_params["page"] = "Video Detection"
            st.rerun()

    m1, m2, m3 = st.columns(3)
    m1.metric("Classifier backbone", settings.backbone.replace("_", "-").title())
    m2.metric("Frame sampling", f"{settings.frame_sample_count} frames")
    m3.metric("Device", "GPU (CUDA)" if get_device() == "cuda" else "CPU")

    privacy_notice()


def page_image_detection(model, face_detector) -> None:
    st.header("Image Detection")
    st.caption("JPG / JPEG / PNG / WEBP up to "
               f"{settings.max_image_size_mb:.0f} MB")

    upload = st.file_uploader(
        "Upload an image",
        type=[ext.lstrip(".") for ext in settings.allowed_image_extensions],
        accept_multiple_files=False,
    )

    if upload is None:
        disclaimer()
        return

    if st.button("Analyse image", type="primary"):
        with st.spinner("Running forensic analysis..."):
            result = analyze_image(
                file_bytes=upload.getvalue(),
                filename=upload.name,
                model=model,
                model_unavailable_reason=st.session_state.get("model_reason"),
                face_detector=face_detector,
            )
        st.session_state["last_image_result"] = result
        _remember_history(result)

    result: ImageAnalysisResult | None = st.session_state.get("last_image_result")
    if result is None or result.file_name != upload.name:
        return

    st.divider()

    if result.status == STATUS_MODEL_UNAVAILABLE:
        _model_banner(result.message)
        return
    if result.status == STATUS_VALIDATION_ERROR:
        st.warning(f"**Upload rejected** - {result.message}")
        return
    if result.status == STATUS_NO_FACE:
        st.warning(f"**{result.message}**\n\nNo facial deepfake verdict is "
                   "reported rather than guessing.")
        if result.annotated_image is None and result.technical:
            st.caption("Face detection backend: "
                       f"{result.technical.get('face_backend', 'n/a')}")
        return
    if result.status != STATUS_SUCCESS:
        st.error(f"**Analysis failed** - {result.message}")
        return

    render_verdict_card(result.prediction,
                        result.manipulation_probability or 0.0,
                        result.confidence or 0.0)

    col_img, col_info = st.columns([3, 2])
    with col_img:
        show_heatmap = st.toggle("Show Grad-CAM attention overlay",
                                 value=result.gradcam_overlay is not None)
        if show_heatmap and result.gradcam_overlay is not None:
            st.image(result.gradcam_overlay, caption="Grad-CAM (DEEPFAKE class)",
                     use_container_width=True)
        elif result.annotated_image is not None:
            st.image(result.annotated_image,
                     caption="Detected faces & per-face scores",
                     use_container_width=True)
    with col_info:
        st.markdown("#### AI Analysis")
        st.markdown(
            f"""
            - **Face detected:** Yes
            - **Faces analyzed:** {result.faces_detected}
            - **Manipulation probability:** {format_percent(result.manipulation_probability)}
            - **Model confidence:** {format_percent(result.confidence)}
            """
        )
        if len(result.face_results) > 1:
            st.markdown("**Per-face breakdown**")
            render_face_rows(result.face_results)
        if result.suspicious_regions:
            st.markdown("**Regions where the model focused** *(indicative only)*")
            st.markdown("\n".join(f"- {r}" for r in result.suspicious_regions))
        else:
            st.caption("Grad-CAM did not concentrate on any named region.")

    with st.expander("Technical analysis"):
        st.json(result.technical)

    _report_downloads(result)
    disclaimer()
    privacy_notice()


def page_video_detection(model, face_detector) -> None:
    st.header("Video Detection")
    st.caption("MP4 / MOV / AVI / MKV / WEBM up to "
               f"{settings.max_video_size_mb:.0f} MB")

    preset_label = st.radio(
        "Frame sampling strategy",
        options=list(FRAME_PRESETS.keys()),
        index=1,
        horizontal=True,
        help="More frames means better temporal coverage but slower CPU "
             "inference.",
    )
    sample_count = FRAME_PRESETS[preset_label]

    upload = st.file_uploader(
        "Upload a video",
        type=[ext.lstrip(".") for ext in settings.allowed_video_extensions],
    )
    if upload is None:
        disclaimer()
        return

    run_key = f"{upload.name}:{sample_count}"
    if st.button("Analyse video", type="primary"):
        progress = st.progress(0.0, text="Validating and sampling frames...")
        try:
            result = analyze_video(
                file_bytes=upload.getvalue(),
                filename=upload.name,
                model=model,
                model_unavailable_reason=st.session_state.get("model_reason"),
                face_detector=face_detector,
                sample_count=sample_count,
            )
            progress.progress(1.0, text="Done.")
        except MemoryError:
            result = VideoAnalysisResult(
                file_name=upload.name,
                status="ERROR",
                message=(
                    "Not enough memory to analyse this video. Try the Fast "
                    "sampling preset or a shorter clip."
                ),
            )
        except Exception:  # noqa: BLE001 - user-facing safety net
            logging.exception("Video analysis crashed")
            result = VideoAnalysisResult(
                file_name=upload.name,
                status="ERROR",
                message="An unexpected error occurred during video analysis.",
            )
        finally:
            progress.empty()
        st.session_state["last_video_result"] = result
        st.session_state["last_video_key"] = run_key
        _remember_history(result)

    result: VideoAnalysisResult | None = st.session_state.get("last_video_result")
    if result is None or st.session_state.get("last_video_key") != run_key:
        return

    st.divider()

    if result.status == STATUS_MODEL_UNAVAILABLE:
        _model_banner(result.message)
        return
    if result.status == STATUS_VALIDATION_ERROR:
        st.warning(f"**Upload rejected** - {result.message}")
        return
    if result.status == STATUS_NO_FACE:
        st.warning(f"**{result.message}**")
        return
    if result.status != STATUS_SUCCESS:
        st.error(f"**Analysis failed** - {result.message}")
        return

    # -------- Overview --------
    render_verdict_card(result.prediction,
                        result.manipulation_probability or 0.0,
                        result.confidence or 0.0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frames analyzed", result.frames_analyzed)
    m2.metric("Faces detected", result.faces_detected)
    m3.metric("Suspicious frames",
              len(result.suspicious_frames),
              help=f">= {settings.deepfake_threshold:.0%} manipulation probability")
    m4.metric("Confidence", format_percent(result.confidence))

    # -------- Frame analysis --------
    st.subheader("Frame analysis")
    chart_col, hist_col = st.columns([3, 2])
    with chart_col:
        chart = frame_probability_chart(result.frame_records)
        if chart is not None:
            st.altair_chart(chart, use_container_width=True)
    with hist_col:
        hist = probability_histogram(result.frame_records)
        if hist is not None:
            st.altair_chart(hist, use_container_width=True)

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Average probability", format_percent(result.avg_probability))
    s2.metric("Median probability", format_percent(result.median_probability))
    s3.metric("Maximum probability", format_percent(result.max_probability))
    s4.metric("Minimum probability", format_percent(result.min_probability))
    s5.metric("Suspicious frame %",
              format_percent(result.suspicious_frame_fraction))

    # -------- Frame inspector --------
    if result.gallery:
        with st.expander("Inspect sampled frames", expanded=False):
            cols = st.columns(4)
            for i, (frame_no, thumb) in enumerate(result.gallery):
                rec = next((r for r in result.frame_records
                            if r.frame_number == frame_no), None)
                caption = (f"frame {frame_no} · "
                           f"{format_percent(rec.probability) if rec and rec.probability == rec.probability else 'n/a'}")
                cols[i % 4].image(thumb, caption=caption,
                                  use_container_width=True)

    with st.expander("Technical analysis"):
        st.json(result.technical)

    _report_downloads(result)
    disclaimer()
    privacy_notice()


def page_history() -> None:
    st.header("Analysis History")
    st.caption("Session-local only - clearing the browser session clears it.")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No analyses yet. Results appear here after you analyse media.")
        return
    if st.button("Clear history"):
        st.session_state["history"] = []
        st.rerun()

    for entry in reversed(history[-25:]):
        colour = {"DEEPFAKE": "#ef4444", "REAL": "#22c55e",
                  "UNCERTAIN": "#eab308"}.get(entry.get("prediction"), "#94a3b8")
        prob = entry.get("probability")
        prob_txt = format_percent(prob) if isinstance(prob, float) else "n/a"
        st.markdown(
            f"""
            <div class="ds-face-row">
              <span>{"🎬" if entry['media_type'] == 'video' else "🖼️"}
              <strong>{entry['file_name']}</strong>
              <span style="color:#94a3b8">· {entry['analyzed_at'][:19].replace('T',' ')}</span></span>
              <strong style="color:{colour}">{entry['prediction'] or entry['status']}
              &nbsp;·&nbsp; {prob_txt}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_about() -> None:
    st.header("About DeepShield AI")
    st.markdown(
        """
        ### How it works
        DeepShield AI runs a genuine ML forensic pipeline:

        1. **Validation** – extension/size/MIME checks, safe temp files.
        2. **Face detection** – MTCNN (fallback: OpenCV Haar) localises faces.
        3. **Alignment** – eye-landmark rotation, margin crops.
        4. **Inference** – an Xception-family CNN trained on manipulated vs.
           authentic faces produces calibrated probabilities.
        5. **Temporal aggregation** – videos combine per-frame scores
           (`0.50·mean + 0.30·p90 + 0.20·max`) into one robust verdict.
        6. **Explainability** – Grad-CAM shows where the model looked.

        ### Reading results
        | Manipulation probability | Verdict |
        |---|---|
        | ≤ 30% | REAL (likely authentic) |
        | 30–70% | UNCERTAIN (inconclusive) |
        | ≥ 70% | DEEPFAKE (potential manipulation) |

        Uncertain evidence is never forced into a binary answer.

        ### Honest limitations
        - A probabilistic detector: **never** definitive proof either way.
        - Performance depends on training data, compression, resolution,
          unseen manipulation methods, and domain shift.
        - CPU inference trades speed for accessibility; GPU accelerates it
          automatically when available.

        ### Datasets used to train serious detectors
        FaceForensics++ · Celeb-DF v2 · DFDC · DeeperForensics -
        see the README for guidance on training your own checkpoint.
        """
    )
    privacy_notice()
    st.caption(f"Backbone: `{settings.backbone}` · Input: "
               f"{settings.input_size}px · Thresholds: real ≤ "
               f"{settings.real_threshold}, fake ≥ {settings.deepfake_threshold}")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _remember_history(result) -> None:
    """Append a lightweight summary row to the session history."""
    entry = {
        "file_name": getattr(result, "file_name", "?"),
        "media_type": getattr(result, "media_type", "?"),
        "prediction": getattr(result, "prediction", None),
        "status": getattr(result, "status", ""),
        "probability": getattr(result, "manipulation_probability", None),
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
    }
    history = st.session_state.setdefault("history", [])
    history.append(entry)
    del history[:-50]  # bound memory


def _report_downloads(result) -> None:
    """TXT / JSON report downloads."""
    st.subheader("Download report")
    txt = generate_text_report(result)
    js = generate_json_report(result)
    stem = Path(getattr(result, "file_name", "analysis")).stem or "analysis"
    d1, d2, _ = st.columns(2)
    with d1:
        st.download_button("⬇ Download TXT report", txt,
                           file_name=f"deepshield_{stem}.txt",
                           mime="text/plain", use_container_width=True)
    with d2:
        st.download_button("⬇ Download JSON report", js,
                           file_name=f"deepshield_{stem}.json",
                           mime="application/json", use_container_width=True)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="DeepShield AI",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    with st.sidebar:
        logo = APP_ROOT / "assets" / "logo.png"
        if logo.is_file():
            st.image(str(logo), width=200)
        st.title("DeepShield AI")
        st.caption("AI-Powered Deepfake Detection\nfor Images & Videos")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        device = get_device()
        st.caption(("⚡ CUDA GPU detected" if device == "cuda"
                    else "🖥 Running inference on CPU"))
        model, reason = cached_model()
        if model is None:
            st.warning("⚠ Classifier weights not configured")
        else:
            st.success(f"✅ Model ready ({model.backbone})")

    st.session_state["model_reason"] = reason

    if page == "Home":
        page_home()
    elif page == "Image Detection":
        page_image_detection(model, cached_face_detector(device))
    elif page == "Video Detection":
        page_video_detection(model, cached_face_detector(device))
    elif page == "Analysis History":
        page_history()
    else:
        page_about()

    st.markdown(
        '<div class="ds-privacy">Uploaded media is processed for analysis '
        'and is not intentionally retained by the application.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
