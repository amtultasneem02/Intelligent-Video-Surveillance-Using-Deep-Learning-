"""Reading frames and turning them into model input.

Every path into the model (training, evaluation, the app) goes through `prepare_frame` and
`make_windows`, so frames are always prepared the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import SIZE, WINDOW

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def prepare_frame(frame: np.ndarray, size: int = SIZE) -> np.ndarray:
    """One frame (grayscale or BGR, any size, uint8 or float) -> float32 (size, size) in [0, 1]."""
    if frame.ndim == 3:
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        elif frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            frame = frame[:, :, 0]
    frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    frame = frame.astype(np.float32)
    if frame.max() > 1.0:
        frame /= 255.0
    return np.clip(frame, 0.0, 1.0)


def load_frame_folder(folder: str | Path, size: int = SIZE) -> np.ndarray:
    """All images in a folder, sorted by name -> (T, size, size) float32."""
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    frames = []
    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not read image {p}")
        frames.append(prepare_frame(img, size))
    return np.stack(frames)


@dataclass
class Video:
    frames: np.ndarray  # (T, SIZE, SIZE) float32 in [0, 1], model input
    previews: list[np.ndarray]  # small BGR frames for display, same length as frames
    fps: float


def read_video(path: str | Path, size: int = SIZE, max_frames: int | None = None,
               preview_width: int = 480) -> Video:
    """Read a video file -> prepared frames plus small colour previews for the app."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames, previews = [], []
    try:
        while max_frames is None or len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(prepare_frame(frame, size))
            h, w = frame.shape[:2]
            scale = preview_width / w
            previews.append(cv2.resize(frame, (preview_width, int(h * scale)), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames could be read from {path}")
    return Video(frames=np.stack(frames), previews=previews, fps=float(fps))


def window_starts(n_frames: int, stride: int = 1, window: int = WINDOW) -> list[int]:
    """Start indices of all windows of `window` frames, `stride` apart, always including the last one."""
    if n_frames < window:
        return []
    starts = list(range(0, n_frames - window + 1, max(1, stride)))
    if starts[-1] != n_frames - window:
        starts.append(n_frames - window)
    return starts


def make_windows(frames: np.ndarray, starts: list[int], window: int = WINDOW) -> np.ndarray:
    """(T, S, S) frames -> (N, S, S, window, 1) model input.

    The model wants time as the third axis, so each (window, S, S) block is transposed to
    (S, S, window). (The first version used numpy.resize here, which scrambles pixels instead.)
    """
    blocks = [np.transpose(frames[s:s + window], (1, 2, 0)) for s in starts]
    return np.stack(blocks)[..., np.newaxis].astype(np.float32)
