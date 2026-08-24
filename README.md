# 🛡️ DeepShield AI

**AI-Powered Deepfake Detection for Images & Videos**

DeepShield AI is a production-ready Streamlit web application that inspects
uploaded images and videos with a genuine machine-learning forensic pipeline
and reports whether faces show signs of AI-generation or manipulation — with
calibrated probabilities, explainability heatmaps, video analytics dashboards,
and downloadable reports.

> **It is a probabilistic detector, not an oracle.** Uncertain evidence is
> reported as *UNCERTAIN* instead of being forced into a binary verdict.

---

## 1. Overview

| | |
|---|---|
| **Verdicts** | `REAL` (likely authentic) · `DEEPFAKE` (potential manipulation) · `UNCERTAIN` (inconclusive) |
| **Inputs** | Images: `.jpg .jpeg .png .webp` · Videos: `.mp4 .mov .avi .mkv .webm` |
| **Pipeline** | Validation → face detection → alignment → CNN inference → aggregation |
| **Explainability** | Grad-CAM attention overlays, per-face breakdown, frame-level charts |
| **Deployment target** | Streamlit Community Cloud (CPU) — GPU used automatically when present |

---

## 2. Features

- 🖼️ **Image detection** — multi-face aware; every detected face is scored individually.
- 🎬 **Video detection** — 16 / 32 / 64-frame sampling presets, batched inference,
  temporal aggregation, suspicious-frame highlighting and a frame inspector gallery.
- 📊 **Video analytics dashboard** — probability-over-frames chart, histogram,
  average/median/max/min statistics, suspicious-frame percentage.
- 🔥 **Grad-CAM heatmaps** — see where the model concentrated its attention
  (eyes/mouth/boundary/skin regions, indicative only).
- 📄 **Downloadable reports** — TXT and JSON, with an honest disclaimer.
- 🧾 **Session history** — recent analyses listed locally in your browser session.
- 🔒 **Security & privacy** — extension/MIME/size validation, filename sanitisation,
  temp files deleted after processing, nothing intentionally retained.
- ⚙️ **CPU-first engineering** — cached models, batch inference, frame sampling;
  CUDA is auto-detected when available.

## 3. Architecture

```mermaid
flowchart TD
    UI[Streamlit UI - app.py]
    V["Input Validation (utils.py)"]
    P["Preprocessing<br/>image · video · face"]
    FD["Face Detection<br/>MTCNN → Haar fallback"]
    MI["ML Inference<br/>models/image_detector.py<br/>models/video_detector.py"]
    AG["Score Aggregation<br/>analysis/aggregation.py"]
    EX["Explainability<br/>Grad-CAM heatmap.py"]
    VS["Visualization<br/>charts.py · ui.py"]
    RG["Report Generation<br/>report_generator.py"]

    UI --> V --> P --> FD --> MI --> AG --> VS --> UI
    MI --> EX --> VS
    AG --> RG --> UI
```

The layers are strictly separated: pure functions (`aggregation`, most of
`preprocessing`) have no I/O; pipelines never raise on bad input; the UI only
orchestrates and renders.

## 4. Detection Pipeline

### Image

```text
Upload → validate (ext/size/decode) → RGB convert
      → face detect (MTCNN, Haar fallback)
      → margin crop + eye-based alignment (224×224)
      → CNN forward → softmax → per-face probabilities
      → aggregate (0.6·max + 0.4·mean across faces)
      → REAL / DEEPFAKE / UNCERTAIN + confidence
```

If no face is found the app reports:

```
No detectable face found.
The system cannot reliably perform facial deepfake analysis.
```

…instead of guessing a verdict.

### Video

```text
Upload → validate format/size/duration → temp file (deleted after use)
      → read metadata (fps, frames, resolution)
      → sample N frames uniformly across the timeline
      → sequential decode (only sampled frames held in memory)
      → face detect + crop + align per sampled frame
      → batched CNN inference over all face crops
      → per-frame score = max over that frame's faces
      → temporal aggregation: final = 0.50·mean + 0.30·p90 + 0.20·max
      → video-level verdict + analytics dashboard
```

The aggregation formula is deliberately robust: `mean` captures dominant
behaviour, `p90` rewards sustained high-risk segments, `max` keeps sensitivity
to short localised manipulations. Multi-face images combine as
`0.6·max + 0.4·mean` because one manipulated face matters more than nine
authentic ones, while the mean guards against single false positives.

### Verdict thresholds (configurable)

| Manipulation probability | Verdict | Display |
|---|---|---|
| ≤ 0.30 | `REAL` | Likely Authentic |
| 0.30 – 0.70 | `UNCERTAIN` | Inconclusive Result |
| ≥ 0.70 | `DEEPFAKE` | Potential Deepfake Detected |

Confidence is reported honestly as `max(p, 1−p)`: an uncertain 51% result is
shown as ~51% confidence, never dressed up as certainty.

## 5. Technology Stack

- **Frontend:** Streamlit + custom CSS (dark cybersecurity theme), Altair charts
- **Backend:** Python 3.10+, PyTorch, torchvision, OpenCV, Pillow, NumPy
- **Face detection:** [facenet-pytorch](https://github.com/timesler/facenet-pytorch) MTCNN (primary),
  OpenCV Haar cascade (offline fallback)
- **Classifier:** Xception-family CNN (default) or EfficientNet-B0 / ResNet-50 backbones
- **Tests:** pytest

See `requirements.txt` for pinned versions (tested: Python 3.11, torch 2.2.x).

## 6. Installation

```bash
git clone https://github.com/<your-user>/DeepShield-AI.git
cd DeepShield-AI

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 7. Model Setup

DeepShield AI ships a **real ML architecture but no pre-trained weights**
(they must be trained by you — see below). This is intentional: shipping
random weights pretending to be a detector would be dishonest. Until weights
are configured, the app runs everything except final inference and clearly
shows:

> **Model unavailable.** Please configure the model weights before running
> production inference.

Two ways to configure:

**Option A – local checkpoint**

1. Train with the included script (below) or obtain weights trained with this
   repo's architecture/backbone.
2. Place the checkpoint at `models/weights/deepshield_image.pt`
   (or set `DEEPSHIELD_IMAGE_MODEL_PATH`).

**Option B – URL download**

```bash
export DEEPSHIELD_IMAGE_MODEL_URL="https://your-host/deepshield_image.pt"
```

Weights are fetched once, cached to disk, then loaded locally.

**Training your own checkpoint**

Prepare aligned 224×224 face crops in ImageFolder layout:

```text
data/train/real/*.png   data/train/fake/*.png
data/val/real/*.png     data/val/fake/*.png
```

Recommended datasets: **FaceForensics++**, **Celeb-DF v2**, **DFDC**,
**DeeperForensics**. Extract faces with the same MTCNN pipeline this repo uses
so training matches inference conditions.

```bash
pip install -r requirements-dev.txt
python train.py --data-dir data --backbone xception --epochs 12 --batch-size 32
```

Training prints Accuracy / Precision / Recall / F1 / ROC-AUC / confusion matrix
per epoch and keeps the best ROC-AUC checkpoint. **Prioritise ROC-AUC**, not raw
accuracy — deepfake sets are often imbalanced.

Checkpoint format produced/consumed:

```python
{"state_dict": model.state_dict(),
 "meta": {"backbone": "xception", "classes": ["real", "fake"], ...}}
```

> Real-world performance depends heavily on training data, compression,
> resolution, unseen manipulation techniques, face quality, video encoding and
> domain shift. No detector generalises to all forgery methods.

## 8. Local Usage

```bash
streamlit run app.py
```

Then open `http://localhost:8501`. Pick *Image Detection* or *Video Detection*
in the sidebar, upload media, press **Analyse**.

Configuration via environment variables (all optional):

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSHIELD_IMAGE_MODEL_PATH` | `models/weights/deepshield_image.pt` | Checkpoint location |
| `DEEPSHIELD_IMAGE_MODEL_URL` | *(empty)* | Auto-download URL for weights |
| `DEEPSHIELD_BACKBONE` | `xception` | `xception` \| `efficientnet_b0` \| `resnet50` |
| `DEEPSHIELD_INPUT_SIZE` | `224` | Model input resolution |
| `DEEPSHIELD_FRAME_SAMPLE_COUNT` | `32` | Default frames analysed per video |
| `DEEPSHIELD_REAL_THRESHOLD` | `0.30` | Below → REAL |
| `DEEPSHIELD_DEEPFAKE_THRESHOLD` | `0.70` | Above → DEEPFAKE |
| `DEEPSHIELD_MAX_IMAGE_SIZE_MB` | `20` | Image upload limit |
| `DEEPSHIELD_MAX_VIDEO_SIZE_MB` | `200` | Video upload limit |

## 9. Streamlit Deployment

1. **Create a GitHub repository** named e.g. `DeepShield-AI`.
2. **Push the project** (weights are git-ignored):

   ```bash
   git add .
   git commit -m "Initial DeepShield AI release"
   git remote add origin https://github.com/<you>/DeepShield-AI.git
   git push -u origin main
   ```

3. **Add model weights**: either commit small weights (<50 MB ideal), host them
   at a public URL and set `DEEPSHIELD_IMAGE_MODEL_URL`, or accept that
   inference stays disabled until weights are configured.
4. **Confirm `requirements.txt`** is committed (it is).
5. Open **https://share.streamlit.io** and sign in with GitHub.
6. Click **New app →** select your repository, branch `main`.
7. Set **Main file path** = `app.py`.
8. *(Optional)* Advanced → Python version 3.11; add env variables/secrets.
9. Click **Deploy!**

### Streamlit Cloud limitations to expect

- **CPU-only** free tier — no CUDA. Inference is slower; prefer the 16-frame preset.
- **~1 GB RAM** ceiling — large videos may fail; limits are configurable downward.
- **Cold starts** — first visit re-installs dependencies and reloads models (~minutes).
- **Model download** happens at first request if using a URL source.
- Very long videos are rejected early (`DEEPSHIELD_MAX_VIDEO_DURATION_S`, default 10 min).

## 10. Configuration

All settings live in [`config.py`](config.py), driven by environment variables
(table above). Thresholds, upload caps, sampling counts and model paths can all
be tuned without code changes.

## 11. Project Structure

```text
DeepShield-AI/
├── app.py                     # Streamlit entry point (navigation + pages)
├── config.py                  # Env-driven settings, thresholds, presets
├── utils.py                   # Validation, sanitisation, temp files, device
├── train.py                   # Optional training/evaluation script
├── requirements.txt           # Runtime dependencies (pinned)
├── requirements-dev.txt       # + pytest, scikit-learn
│
├── models/
│   ├── image_detector.py      # Xception / EfficientNet / ResNet architectures
│   ├── video_detector.py      # Batched face-crop inference engine
│   ├── face_detector.py       # MTCNN + Haar fallback wrapper
│   └── model_loader.py        # Strict checkpoint loading (never fakes results)
│
├── preprocessing/
│   ├── image_preprocessing.py # Resize / normalise / tensorise
│   ├── video_preprocessing.py # Frame sampling, sequential decoding, thumbnails
│   └── face_processing.py     # Crop, align, batch face crops
│
├── analysis/
│   ├── image_analysis.py      # End-to-end image pipeline + result dataclass
│   ├── video_analysis.py      # End-to-end video pipeline + result dataclass
│   └── aggregation.py         # Documented score-aggregation strategies
│
├── visualization/
│   ├── charts.py              # Altair frame-probability chart, histogram
│   ├── heatmap.py             # Memory-light Grad-CAM + region mapping
│   └── ui.py                  # Theme CSS, verdict cards, notices
│
├── reports/
│   └── report_generator.py    # TXT + JSON report builders
│
├── assets/logo.png
├── tests/                     # pytest suite (46 tests)
└── .streamlit/config.toml     # Theme + server settings
```

## 12. Performance

- Models and face detectors are cached once per process (`st.cache_resource`).
- Face crops from all sampled frames are inferred in **batches** (default 16).
- Only sampled frames are decoded; videos are never fully loaded into memory.
- Grad-CAM rebuilds only the tiny classifier-head graph, not the backbone.
- CPU: a 32-frame 1080p clip analyses in well under a minute on typical cloud CPUs.

## 13. Limitations

- Probabilistic detector — **not proof** of authenticity or manipulation.
- Requires a detectable face; non-facial media returns a clear NO_FACE result.
- Generalisation depends on training data diversity; novel generators may evade it.
- Heavy compression / low resolution reduces reliability.
- CPU environments trade speed for accessibility.

## 14. Privacy

Uploaded media is processed **in memory**; video bytes touch a temporary file
only inside a context manager that deletes it immediately afterwards. Analysis
history lives in your browser session only. Nothing is persisted server-side by
the application. *(If you deploy with logging services, their policies apply.)*

## 15. Security

Extension allow-lists, MIME-consistent decoding, size caps, filename
sanitisation, randomised temp paths, strict checkpoint validation, and zero
execution of uploaded content. Uploaded data is never trusted — metadata lies.

## 16. Testing

```bash
pip install -r requirements-dev.txt
pytest tests -v
```

Covers: valid/corrupt/no-face/multi-face inputs, video sampling and decoding,
aggregation formulas, threshold semantics, checkpoint loading (present /
missing / corrupt), deterministic CPU inference, GPU inference when available,
Grad-CAM mechanics, temp-file cleanup and report generation. Synthetic media is
generated on the fly — no binaries in the repo.

## 17. Future Improvements

- Temporal transformer head (e.g., LSTM/attention over frame embeddings).
- Frequency-domain artefact features (F3Net-style).
- ONNX Runtime / TorchScript export for faster CPU inference.
- Audio-visual consistency checks.
- Per-frame Grad-CAM filmstrip for videos.
- Benchmark harness across Celeb-DF / DFDC splits.

## 18. Disclaimer

Results are generated by an AI model and **should not be treated as definitive
proof** of authenticity or manipulation. Always corroborate with additional
forensic evidence and human review. Accuracy claims depend entirely on the
checkpoint you supply — evaluate it on held-out data before trusting it.

## 19. License

MIT License — see `LICENSE`. You are responsible for complying with dataset
licenses (FaceForensics++, DFDC, etc.) when training models.
