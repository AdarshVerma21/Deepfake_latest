"""Reusable UI components: theme CSS, verdict cards, metric tiles."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from config import settings

#: Verdict metadata: label -> (css class, headline, colour).
_VERDICTS = {
    "DEEPFAKE": ("fake", "Potential Deepfake Detected", "#ef4444"),
    "REAL": ("real", "Likely Authentic", "#22c55e"),
    "UNCERTAIN": ("uncertain", "Inconclusive Result", "#eab308"),
}

_CSS = """
<style>
    :root {
        --ds-bg: #0b1220;
        --ds-card: #101a2e;
        --ds-border: #1e2a44;
        --ds-accent: #38bdf8;
        --ds-text: #e2e8f0;
        --ds-muted: #94a3b8;
    }
    div[data-testid="stAppViewContainer"] {
        background:
            radial-gradient(1200px 500px at 80% -10%, rgba(56,189,248,.14), transparent 60%),
            radial-gradient(900px 420px at -10% 110%, rgba(129,140,248,.12), transparent 60%),
            var(--ds-bg);
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1526, #0a1120);
        border-right: 1px solid var(--ds-border);
    }
    .ds-hero { text-align: center; padding: 2.2rem 1rem 1.4rem; }
    .ds-hero h1 {
        font-size: 3rem; font-weight: 800; letter-spacing: -1px;
        background: linear-gradient(90deg, #38bdf8, #818cf8 60%, #c084fc);
        -webkit-background-clip: text; background-clip: text;
        color: transparent; margin-bottom: .2rem;
    }
    .ds-hero p.sub { color: var(--ds-muted); font-size: 1.05rem; margin-top: 0; }
    .ds-badge {
        display: inline-block; padding: .28rem .85rem; border-radius: 999px;
        border: 1px solid var(--ds-border); background: rgba(56,189,248,.08);
        color: var(--ds-accent); font-size: .8rem; letter-spacing: .08em;
        text-transform: uppercase; margin-top: .8rem;
    }
    .ds-card {
        background: var(--ds-card); border: 1px solid var(--ds-border);
        border-radius: 16px; padding: 1.25rem 1.4rem; margin: .6rem 0;
    }
    .ds-card h3, .ds-card h4 { margin-top: 0; }
    .ds-verdict { border-radius: 18px; padding: 1.5rem 1.6rem; margin: 1rem 0;
        border: 1px solid var(--ds-border); }
    .ds-verdict.fake   { background: linear-gradient(135deg, rgba(239,68,68,.16), rgba(239,68,68,.04)); }
    .ds-verdict.real   { background: linear-gradient(135deg, rgba(34,197,94,.15), rgba(34,197,94,.03)); }
    .ds-verdict.uncertain { background: linear-gradient(135deg, rgba(234,179,8,.15), rgba(234,179,8,.03)); }
    .ds-verdict .label { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase;
        color: var(--ds-muted); }
    .ds-verdict .headline { font-size: 1.7rem; font-weight: 800; margin: .25rem 0 .6rem; }
    .ds-meter { height: 10px; border-radius: 999px; background: rgba(148,163,184,.18);
        overflow: hidden; margin: .5rem 0 .25rem; }
    .ds-meter > span { display: block; height: 100%; border-radius: 999px; }
    .ds-face-row { display: flex; justify-content: space-between; padding: .45rem .75rem;
        border: 1px solid var(--ds-border); border-radius: 10px; margin: .35rem 0;
        background: rgba(15,26,46,.6); }
    .ds-privacy { color: var(--ds-muted); font-size: .82rem; text-align: center;
        padding: .8rem 0 2rem; }
    div[data-testid="stMetric"] {
        background: var(--ds-card); border: 1px solid var(--ds-border);
        border-radius: 12px; padding: .9rem 1rem;
    }
</style>
"""


def inject_css() -> None:
    """Apply the DeepShield theme."""
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(subtitle: str = "AI-Powered Deepfake Detection for Images & Videos",
         badge: str = "Probabilistic forensic analysis") -> None:
    """Render the landing hero block."""
    st.markdown(
        f"""
        <div class="ds-hero">
          <h1>DeepShield&nbsp;AI</h1>
          <p class="sub">{subtitle}</p>
          <span class="ds-badge">{badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_meter(value: float, colour: str) -> str:
    """HTML meter bar for a 0..1 probability."""
    pct = max(0.0, min(1.0, value)) * 100
    return (
        f'<div class="ds-meter"><span style="width:{pct:.1f}%;'
        f'background:{colour}"></span></div>'
    )


def render_verdict_card(prediction: Optional[str], probability: float,
                        confidence: float) -> None:
    """Big coloured verdict card used by both detection pages."""
    css_class, headline, colour = _VERDICTS.get(prediction or "UNCERTAIN",
                                                _VERDICTS["UNCERTAIN"])
    st.markdown(
        f"""
        <div class="ds-verdict {css_class}">
          <div class="label">Final prediction</div>
          <div class="headline" style="color:{colour}">
            {headline}
          </div>
          <div style="color:#e2e8f0">{probability*100:.1f}% manipulation probability
          &nbsp;&middot;&nbsp; Confidence {confidence*100:.1f}%</div>
          {probability_meter(probability, colour)}
          <div style="color:#94a3b8;font-size:.8rem;margin-top:.5rem">
            Thresholds &mdash; REAL &le; {settings.real_threshold:.0%} &nbsp;|&nbsp;
            DEEPFAKE &ge; {settings.deepfake_threshold:.0%} &nbsp;|&nbsp;
            between: inconclusive
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_face_rows(face_results: list) -> None:
    """Per-face probability rows (multi-face media)."""
    for face in face_results:
        prob = face.get("probability", 0.0)
        colour = ("#ef4444" if prob >= settings.deepfake_threshold
                  else "#22c55e" if prob <= settings.real_threshold
                  else "#eab308")
        st.markdown(
            f"""
            <div class="ds-face-row">
              <span>{face['label']}</span>
              <strong style="color:{colour}">{prob*100:.1f}% deepfake
              probability</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )


def privacy_notice() -> None:
    """Displayed wherever uploads are processed."""
    st.caption(
        "Uploaded media is processed in memory for analysis and is not "
        "intentionally retained by the application. Temporary files are "
        "deleted immediately after processing."
    )


def disclaimer() -> None:
    """Probabilistic-detector disclaimer."""
    st.info(
        "DeepShield AI is a **probabilistic detector**, not absolute proof of "
        "authenticity or manipulation. Results depend on training data, video "
        "quality and compression, and should be reviewed alongside other "
        "forensic evidence."
    )
