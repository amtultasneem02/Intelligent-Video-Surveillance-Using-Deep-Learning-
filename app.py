"""Intelligent Video Surveillance: web app.

Run:  streamlit run app.py   (or double-click run.bat on Windows)

Upload a CCTV video. The trained autoencoder scores every frame. A moment is marked abnormal when
the model rebuilds it worse than any normal footage it was checked on AND it is one of the least
regular moments of the video. Abnormal moments are listed with their times.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from ivs.config import MODEL_FILE, REGULARITY_CUT, THRESHOLD_FILE
from ivs.detect import analyse
from ivs.frames import Video, load_frame_folder, read_video
from ivs.scoring import Threshold

st.set_page_config(page_title="Intelligent Video Surveillance", page_icon="🎥", layout="wide")

SAMPLE_DIR = Path("testVideos")
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "m4v"]


@st.cache_resource(show_spinner="Loading the model...")
def get_model(path: str):
    from ivs.model import load

    return load(path)


def frames_to_video(folder: Path, fps: float = 10.0) -> Video:
    """A folder of frames (e.g. a UCSD test clip) as a Video."""
    frames = load_frame_folder(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".tif", ".png", ".jpg", ".jpeg", ".bmp"})
    previews = []
    for p in files:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        previews.append(cv2.resize(img, (480, int(h * 480 / w))))
    return Video(frames=frames, previews=previews, fps=fps)


def score_chart(result):
    import matplotlib.pyplot as plt

    t = np.arange(len(result.errors)) / result.video.fps
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    ax1.plot(t, result.errors, color="#1f6f8b", linewidth=1.4, label="frame error")
    ax1.axhline(result.threshold, color="#e4572e", linestyle="--", linewidth=1.2, label="learned threshold")
    ax1.set_ylabel("reconstruction error")
    ax2.plot(t, result.regularity, color="#3a7d44", linewidth=1.4, label="regularity (1 = most normal)")
    if result.regularity_cut is not None:
        ax2.axhline(result.regularity_cut, color="#e4572e", linestyle="--", linewidth=1.2, label="sensitivity")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_ylabel("regularity")
    ax2.set_xlabel("time (seconds)")
    for ax in (ax1, ax2):
        for e in result.events:
            a, b = e.seconds(result.video.fps)
            ax.axvspan(a, b, color="#e4572e", alpha=0.18)
        ax.set_xlim(0, max(t[-1], 1e-6))
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def framed(preview: np.ndarray, abnormal: bool, text: str) -> np.ndarray:
    img = preview.copy()
    color = (46, 87, 228) if abnormal else (90, 160, 60)  # BGR: red / green
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), color, 6)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), color, -1)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- sidebar ----------
st.sidebar.title("Settings")
model_path = Path(MODEL_FILE)
th_path = Path(THRESHOLD_FILE)
if not model_path.exists():
    st.title("Intelligent Video Surveillance")
    st.error(f"No trained model at `{model_path}`. Train one first: `python -m ivs.train --data data` "
             "(see README), or download the trained model into the `model` folder.")
    st.stop()

learned = Threshold.load(th_path) if th_path.exists() else None
base = learned.value if learned else 0.01
if learned:
    st.sidebar.caption(f"Learned threshold: {learned.value:.5f} "
                       f"({learned.percentile:g}th percentile of {learned.normal_frames} normal frames)")
cut = st.sidebar.slider(
    "Sensitivity", 0.1, 0.9, float(REGULARITY_CUT), 0.05,
    help="How unusual a moment must be compared with the rest of this video. "
         "Higher = more alarms, lower = only the strangest moments.")
with st.sidebar.expander("Advanced"):
    scale = st.slider("Error threshold scale", 0.5, 2.0, 1.0, 0.05,
                      help="1.0 = the threshold learned from normal footage. Below 1 lets more frames alarm.")
    use_threshold = st.checkbox("Also require error above the threshold", value=True,
                                help="Untick to flag the least regular moments of any video, even a calm one.")
threshold = base * scale if use_threshold else -np.inf
st.sidebar.write(f"Alarm when regularity < **{cut:.2f}**"
                 + (f" and frame error > **{threshold:.5f}**" if use_threshold else ""))
stride = st.sidebar.select_slider("Speed", options=[1, 2, 3, 5], value=2,
                                  format_func=lambda s: {1: "Most detail", 2: "Balanced", 3: "Faster", 5: "Fastest"}[s])
min_frames = st.sidebar.number_input("Shortest event (frames)", 1, 50, 5)
max_frames = st.sidebar.number_input("Read at most (frames)", 50, 20000, 3000, step=50)

# ---------- main ----------
st.title("Intelligent Video Surveillance")
st.write("Spatio-temporal autoencoder that learned what normal footage of a scene looks like. "
         "Moments it cannot rebuild well are flagged as abnormal.")

source = st.radio("Video", ["Upload a video", "Use a sample"], horizontal=True)
video: Video | None = None
label = ""
if source == "Upload a video":
    up = st.file_uploader("CCTV video", type=VIDEO_TYPES)
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
            tmp.write(up.read())
            tmp_path = tmp.name
        try:
            video = read_video(tmp_path, max_frames=int(max_frames))
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        label = up.name
else:
    samples = sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower().lstrip(".") in VIDEO_TYPES) if SAMPLE_DIR.exists() else []
    from ivs.dataset import clip_folders, find_ped2

    try:
        ped2_tests = clip_folders(find_ped2("data") / "Test")
    except FileNotFoundError:
        ped2_tests = []
    options = [str(p) for p in samples] + [f"UCSD Ped2 / {p.name}" for p in ped2_tests]
    if not options:
        st.info("No samples yet. Put videos in `testVideos/`, or run `python scripts/download_ucsd.py` "
                "and `python scripts/make_samples.py`.")
    else:
        choice = st.selectbox("Sample", options)
        if choice.startswith("UCSD Ped2 / "):
            folder = next(p for p in ped2_tests if p.name == choice.split(" / ")[1])
            video = frames_to_video(folder)
        else:
            video = read_video(choice, max_frames=int(max_frames))
        label = choice

if video is not None:
    if len(video.frames) < 10:
        st.warning("The video needs at least 10 frames.")
        st.stop()
    st.caption(f"{label}: {len(video.frames)} frames, {video.fps:.1f} fps, {len(video.frames) / video.fps:.1f} s")

    if st.button("Analyse", type="primary"):
        bar = st.progress(0.0, text="Scoring frames...")
        model = get_model(str(model_path))
        st.session_state["result"] = analyse(model, video, threshold, stride=stride, min_frames=int(min_frames),
                                             regularity_cut=cut, progress=lambda p: bar.progress(p, text=f"Scoring frames... {int(p * 100)}%"))
        st.session_state["label"] = label
        bar.empty()

result = st.session_state.get("result")
if result is not None and st.session_state.get("label") == label:
    # Re-apply the current settings without re-scoring.
    result.recompute(threshold, cut, int(min_frames))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Abnormal events", len(result.events))
    c2.metric("Abnormal time", f"{result.abnormal.sum() / result.video.fps:.1f} s")
    c3.metric("Abnormal frames", f"{100 * result.abnormal.mean():.0f}%")
    c4.metric("Highest error", f"{result.errors.max() / base:.1f}x learned threshold")

    st.subheader("Frame error and regularity over time")
    st.pyplot(score_chart(result), clear_figure=True)

    rows = result.events_table()
    st.subheader("Abnormal events")
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
        buf = io.StringIO()
        import csv

        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        st.download_button("Download events (CSV)", buf.getvalue(), file_name="abnormal_events.csv", mime="text/csv")
        cols = st.columns(min(4, len(result.events)))
        for col, e in zip(cols * ((len(result.events) + len(cols) - 1) // len(cols)), result.events):
            a, b = e.seconds(result.video.fps)
            col.image(framed(result.video.previews[e.peak_frame], True, f"{a:.1f}s to {b:.1f}s"), width="stretch")
    else:
        st.success("No abnormal events at this sensitivity.")

    st.subheader("Look at any moment")
    i = st.slider("Frame", 0, len(result.errors) - 1, int(result.events[0].peak_frame) if result.events else 0)
    ab = bool(result.abnormal[i])
    st.image(framed(result.video.previews[i], ab,
                    f"{'ABNORMAL' if ab else 'Normal'}  {i / result.video.fps:.1f}s  error {result.errors[i]:.5f}"),
             width=520)
