"""Altair charts for the video analytics dashboard.

Uses Altair only (shipped with Streamlit) - no extra plotting
dependencies are added to the deployment image.
"""

from __future__ import annotations

from typing import List

import altair as alt
import numpy as np
import pandas as pd

from analysis.video_analysis import FrameRecord
from config import settings


def _records_dataframe(records: List[FrameRecord]) -> pd.DataFrame:
    rows = [
        {
            "frame": rec.frame_number,
            "time_s": rec.timestamp_s,
            "probability": rec.probability if np.isfinite(rec.probability) else np.nan,
            "faces": rec.n_faces,
            "status": (
                "Suspicious" if rec.suspicious
                else "Inconclusive" if (
                    np.isfinite(rec.probability)
                    and rec.probability > settings.real_threshold
                )
                else "Likely real"
            ),
        }
        for rec in records
    ]
    return pd.DataFrame(rows)


def frame_probability_chart(records: List[FrameRecord]):
    """Frame number vs deepfake probability with threshold guides."""
    df = _records_dataframe(records)
    if df.empty:
        return None

    base = alt.Chart(df).encode(
        x=alt.X("frame:Q", title="Sampled frame number"),
        y=alt.Y("probability:Q", title="Deepfake probability",
                scale=alt.Scale(domain=[0, 1])),
        tooltip=["frame:Q", "probability:Q", "faces:Q", "status:N"],
    )

    line = base.mark_line(point=True, strokeWidth=2, color="#38bdf8").encode(
        color=alt.Color(
            "status:N",
            scale=alt.Scale(
                domain=["Likely real", "Inconclusive", "Suspicious"],
                range=["#22c55e", "#eab308", "#ef4444"],
            ),
            legend=alt.Legend(title=None, orient="top"),
        )
    )

    fake_line = alt.Chart(
        pd.DataFrame({"y": [settings.deepfake_threshold]})
    ).mark_rule(color="#ef4444", strokeDash=[5, 4]).encode(y="y:Q")

    real_line = alt.Chart(
        pd.DataFrame({"y": [settings.real_threshold]})
    ).mark_rule(color="#22c55e", strokeDash=[5, 4]).encode(y="y:Q")

    chart = (line + fake_line + real_line).interactive()
    chart = chart.properties(height=320)
    return chart.configure_view(stroke=None)


def probability_histogram(records: List[FrameRecord]):
    """Distribution of frame-level manipulation probabilities."""
    df = _records_dataframe(records).dropna(subset=["probability"])
    if df.empty:
        return None
    chart = (
        alt.Chart(df)
        .mark_bar(color="#818cf8")
        .encode(
            x=alt.X("probability:Q", bin=alt.Bin(maxbins=16),
                    title="Deepfake probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("count()", title="Frames"),
            tooltip=["count()"],
        )
        .properties(height=240)
    )
    return chart.configure_view(stroke=None)
