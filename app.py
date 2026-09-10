"""
app.py — Streamlit UI for the Moment-DETR baseline.

Extends the existing, working Moment-DETR pipeline (run_on_video/run.py)
with real video clip extraction and an interactive UI. Does NOT modify,
retrain, or replace the Moment-DETR model in any way — it only consumes
the structured predictions that MomentDETRPredictor.localize_moment()
already returns.

Run with:
    streamlit run app.py
(run from the repository root, same place you'd run run_on_video/run.py)
"""

import os
import sys
import uuid
import zipfile

import streamlit as st
import torch

# Ensure repo root is importable regardless of how streamlit was launched
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_on_video.run import MomentDETRPredictor  # noqa: E402  (existing, unmodified)
from extension.attribute_matching import rerank_with_attributes
from run_on_video.clip_extractor import (
    get_video_duration,
    normalize_and_validate_scored,
    extract_clip,
    format_timestamp,
)

CKPT_PATH = "run_on_video/moment_detr_ckpt/model_best.ckpt"
OUTPUT_ROOT = "outputs"
MAX_VIDEO_SECONDS = (
    150  # hard limit of this pretrained checkpoint's positional embeddings
)


st.set_page_config(page_title="Moment-DETR Video Moment Retrieval", layout="wide")


@st.cache_resource(show_spinner="Loading Moment-DETR model (first run only)...")
def load_predictor():
    """Loaded once per server process and cached across reruns/sessions."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = MomentDETRPredictor(
        ckpt_path=CKPT_PATH,
        clip_model_name_or_path="ViT-B/32",
        device=device,
    )
    return predictor, device


def new_session_dir():
    session_id = uuid.uuid4().hex[:10]
    session_dir = os.path.join(OUTPUT_ROOT, f"session_{session_id}")
    os.makedirs(os.path.join(session_dir, "clips"), exist_ok=True)
    return session_dir


def run_pipeline(uploaded_video, query_text, padding):
    """Runs the full pipeline ONCE: save upload -> inference -> rerank -> validate -> extract.

    Returns a result dict on success, or None on a fatal error (with the
    error already surfaced to the user via the status widget).
    """
    session_dir = new_session_dir()
    video_path = os.path.join(session_dir, "original_video.mp4")
    with open(video_path, "wb") as f:
        f.write(uploaded_video.getbuffer())

    status = st.status("Running pipeline...", expanded=True)
    status.write("✅ Video uploaded")

    try:
        duration = get_video_duration(video_path)
    except Exception as e:
        status.update(label="Failed to read video", state="error")
        status.write(f"Could not read video metadata: {e}")
        return None
    status.write(f"✅ Video duration: {duration:.2f}s")

    if duration > MAX_VIDEO_SECONDS + 2:
        status.write(
            f"⚠️ This video is {duration:.1f}s long. The pretrained checkpoint's "
            f"positional embeddings only support up to {MAX_VIDEO_SECONDS}s "
            f"({MAX_VIDEO_SECONDS // 2} x 2-second clips). Please upload a shorter clip."
        )
        status.update(label="Video too long for this checkpoint", state="error")
        return None

    try:
        predictor, device = load_predictor()
        status.write(f"✅ Model loaded ({device})")
    except Exception as e:
        status.update(label="Model load failed", state="error")
        status.write(str(e))
        return None

    status.write("⏳ Running Moment-DETR inference...")
    try:
        raw_predictions = predictor.localize_moment(
            video_path=video_path, query_list=[query_text]
        )
    except Exception as e:
        status.update(label="Inference failed", state="error")
        status.write(str(e))
        return None
    status.write("✅ Moment-DETR inference complete")

    # --- convert raw [start, end, score] triples into the dict format
    #     rerank_with_attributes() expects ---
    raw_windows = raw_predictions[0]["pred_relevant_windows"]
    candidates = [
        {"start": w[0], "end": w[1], "temporal_score": w[2]}
        for w in raw_windows
    ]

    status.write("⏳ Re-ranking with attribute matching...")
    try:
        scored_candidates = rerank_with_attributes(
            video_path, candidates, [query_text]
        )
    except Exception as e:
        status.update(label="Attribute re-ranking failed", state="error")
        status.write(str(e))
        return None
    status.write("✅ Attribute re-ranking complete")

    normalized = normalize_and_validate_scored(scored_candidates, duration, padding=padding)
    n_valid = sum(1 for r in normalized if r["valid"])
    status.write(
        f"✅ Combined ranking ready: {len(normalized)} candidates ({n_valid} valid)"
    )

    status.write("⏳ Extracting clips...")
    clips_dir = os.path.join(session_dir, "clips")
    for r in normalized:
        if not r["valid"]:
            r["clip_path"] = None
            r["extraction_error"] = r["reason"]
            continue
        ok, result = extract_clip(
            video_path, r["padded_start"], r["padded_end"], clips_dir, r["index"]
        )
        if ok:
            r["clip_path"] = result
            r["extraction_error"] = None
        else:
            r["clip_path"] = None
            r["extraction_error"] = result

    n_extracted = sum(1 for r in normalized if r.get("clip_path"))
    status.write(
        f"✅ Clip extraction complete: {n_extracted}/{len(normalized)} clips generated"
    )
    status.update(label="Pipeline complete", state="complete")

    return dict(
        session_dir=session_dir,
        video_path=video_path,
        video_duration=duration,
        predictions=normalized,
        query=query_text,
    )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🎥 Natural Language Video Moment Retrieval")
st.caption(
    "Moment-DETR baseline — upload a video, describe a moment, get the matching clip(s)."
)

for key, default in [
    ("session_dir", None),
    ("predictions", None),
    ("video_duration", None),
    ("query", None),
    ("zip_path", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Settings")
    confidence_threshold = st.slider(
        "Confidence threshold (filters displayed results)", 0.0, 1.0, 0.0, 0.01
    )
    padding = st.number_input(
        "Padding around detected moment (seconds)",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.5,
    )
    st.caption(f"Note: this checkpoint supports videos up to {MAX_VIDEO_SECONDS}s.")

uploaded_video = st.file_uploader(
    "Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"]
)
query_text = st.text_input(
    "Describe the moment you're looking for",
    placeholder="e.g. Chef makes pizza and cuts it up.",
)

if uploaded_video is not None:
    st.video(uploaded_video)
    st.caption(
        f"File: {uploaded_video.name} — {uploaded_video.size / (1024 * 1024):.2f} MB"
    )

analyze_clicked = st.button(
    "Analyze Video",
    type="primary",
    disabled=(uploaded_video is None or not query_text.strip()),
)

if analyze_clicked and uploaded_video is not None and query_text.strip():
    result = run_pipeline(uploaded_video, query_text, padding)
    if result is not None:
        st.session_state.session_dir = result["session_dir"]
        st.session_state.video_duration = result["video_duration"]
        st.session_state.predictions = result["predictions"]
        st.session_state.query = result["query"]
        st.session_state.zip_path = None  # invalidate any previous zip

# ---------------------------------------------------------------------------
# Results (rendered from session_state so reruns from download clicks etc.
# do NOT re-trigger inference or re-extraction)
# ---------------------------------------------------------------------------
if st.session_state.predictions:
    st.divider()
    st.subheader(f"Results for: \u201c{st.session_state.query}\u201d")

    preds = st.session_state.predictions
    shown = [p for p in preds if p["score"] >= confidence_threshold]

    if not shown:
        st.info(
            "No relevant moments were detected above the current confidence threshold."
        )
    else:
        for p in shown:
            with st.container(border=True):
                st.markdown(f"**Clip {p['index']} — confidence {p['score']:.4f}**")
                st.write(
                    f"Detected timestamp: `{format_timestamp(p['start'])} → {format_timestamp(p['end'])}` "
                    f"({p['duration']:.2f}s)"
                )
                if padding > 0 and p["valid"]:
                    st.caption(
                        f"Extracted range (with {padding:.1f}s padding): "
                        f"{format_timestamp(p['padded_start'])} → {format_timestamp(p['padded_end'])}"
                    )

                if p.get("clip_path"):
                    st.video(p["clip_path"])
                    with open(p["clip_path"], "rb") as f:
                        st.download_button(
                            f"⬇ Download Clip {p['index']}",
                            data=f.read(),
                            file_name=os.path.basename(p["clip_path"]),
                            mime="video/mp4",
                            key=f"dl_{p['index']}",
                        )
                elif not p["valid"]:
                    st.warning(f"Skipped — invalid prediction ({p['reason']}).")
                else:
                    st.error(
                        f"Clip {p['index']} could not be extracted: {p.get('extraction_error')}"
                    )

        ok_clips = [p for p in shown if p.get("clip_path")]
        if ok_clips:
            st.divider()
            if st.button("📦 Prepare Download All (ZIP)"):
                zip_path = os.path.join(
                    st.session_state.session_dir, "moment_detr_clips.zip"
                )
                with zipfile.ZipFile(zip_path, "w") as zf:
                    for p in ok_clips:
                        zf.write(p["clip_path"], arcname=f"clip_{p['index']:03d}.mp4")
                st.session_state.zip_path = zip_path

            if st.session_state.zip_path and os.path.exists(st.session_state.zip_path):
                with open(st.session_state.zip_path, "rb") as f:
                    st.download_button(
                        "⬇ Download All Clips (ZIP)",
                        data=f.read(),
                        file_name="moment_detr_clips.zip",
                        mime="application/zip",
                    )