"""Turning reconstruction errors into per-frame scores, alarms and events."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import MIN_EVENT_FRAMES, REGULARITY_CUT, THRESHOLD_PERCENTILE, WINDOW
from .frames import make_windows, window_starts


# The first frames of a window are rebuilt worse: the ConvLSTM has not seen any motion yet. On normal
# clips kept out of training, the first frames of a video scored up to 1.5x the median for this reason.
WARMUP = 3


def frame_errors(model, frames: np.ndarray, stride: int = 1, batch_size: int = 8,
                 window: int = WINDOW, progress=None, warmup: int = WARMUP) -> np.ndarray:
    """Reconstruction error for every frame of one clip.

    The model rebuilds overlapping windows of `window` frames. For each window we take the mean
    squared error of each of its frames, and a frame's error is the average over the windows that
    contain it, leaving out the first `warmup` positions of a window (see WARMUP). The first frames of
    a video, which only ever sit in those positions, take the error of the first frame that doesn't.
    Returns (T,) float32. Clips shorter than one window return an empty array.
    """
    n = len(frames)
    starts = window_starts(n, stride, window)
    if not starts:
        return np.zeros(0, dtype=np.float32)
    total = np.zeros(n, dtype=np.float64)
    count = np.zeros(n, dtype=np.float64)
    for b in range(0, len(starts), batch_size):
        batch_starts = starts[b:b + batch_size]
        x = make_windows(frames, batch_starts, window)
        y = model.predict(x, verbose=0)
        # (N, S, S, window, 1) -> per-frame MSE (N, window)
        per_frame = np.mean((x - y) ** 2, axis=(1, 2, 4))
        for s, errs in zip(batch_starts, per_frame):
            total[s + warmup:s + window] += errs[warmup:]
            count[s + warmup:s + window] += 1
        if progress:
            progress(min(1.0, (b + len(batch_starts)) / len(starts)))
    covered = np.flatnonzero(count)
    out = total / np.maximum(count, 1)
    if covered.size:
        out[:covered[0]] = out[covered[0]]          # the very first frames of the video
        gaps = np.flatnonzero(count == 0)
        gaps = gaps[gaps > covered[0]]
        if gaps.size:                               # only with a stride larger than window - warmup
            out[gaps] = np.interp(gaps, covered, out[covered])
    return out.astype(np.float32)


def regularity(errors: np.ndarray) -> np.ndarray:
    """Regularity score per frame as in the paper: 1 = most normal frame of this clip, 0 = least normal.

    It is normalised within one clip, so it is good for comparing moments inside a video and for
    the AUC benchmark, but not for deciding alarms on its own (every clip has a 0 somewhere).
    """
    if errors.size == 0:
        return errors
    lo, hi = float(errors.min()), float(errors.max())
    if hi - lo < 1e-12:
        return np.ones_like(errors)
    return 1.0 - (errors - lo) / (hi - lo)


def smooth(values: np.ndarray, k: int = 5) -> np.ndarray:
    """Moving average over k frames, same length as the input."""
    if values.size == 0 or k <= 1:
        return values
    k = min(k, values.size)
    pad = k // 2
    padded = np.pad(values, (pad, k - 1 - pad), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid").astype(values.dtype)


@dataclass
class Threshold:
    value: float          # frame error above this raises an alarm
    percentile: float     # which percentile of normal-footage errors it came from
    normal_mean: float
    normal_std: float
    normal_frames: int    # how many normal frames it was computed from

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Threshold":
        return cls(**json.loads(Path(path).read_text()))


def fit_threshold(normal_errors: np.ndarray, percentile: float = THRESHOLD_PERCENTILE) -> Threshold:
    """Alarm threshold learned from footage known to be normal (replaces the fixed 0.00068)."""
    e = np.asarray(normal_errors, dtype=np.float64)
    if e.size == 0:
        raise ValueError("Need some normal frames to set a threshold")
    return Threshold(
        value=float(np.percentile(e, percentile)),
        percentile=float(percentile),
        normal_mean=float(e.mean()),
        normal_std=float(e.std()),
        normal_frames=int(e.size),
    )


@dataclass
class Event:
    start: int       # first frame index (inclusive)
    end: int         # last frame index (inclusive)
    peak: float      # highest error inside the event
    peak_frame: int

    def seconds(self, fps: float) -> tuple[float, float]:
        return self.start / fps, (self.end + 1) / fps


def alarm_frames(errors: np.ndarray, threshold: float, regularity_cut: float | None = REGULARITY_CUT) -> np.ndarray:
    """Which frames raise an alarm.

    A frame is flagged when its error is above the threshold learned from normal footage AND it is
    one of the least regular moments of this video (regularity below `regularity_cut`). The first
    test alone flags almost everything in a scene busier than the training footage; the second
    alone always flags something, even in a calm video. Together they need both.
    Pass regularity_cut=None to use the threshold alone.
    """
    errors = np.asarray(errors)
    mask = errors > threshold
    if regularity_cut is not None and errors.size:
        mask &= regularity(errors) < regularity_cut
    return mask


def events_from_mask(mask: np.ndarray, errors: np.ndarray, min_frames: int = MIN_EVENT_FRAMES,
                     gap: int = 3) -> list[Event]:
    """Runs of flagged frames, joined across short gaps, at least `min_frames` long."""
    runs: list[list[int]] = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if runs and i - runs[-1][1] - 1 <= gap:
                runs[-1][1] = j
            else:
                runs.append([i, j])
            i = j + 1
        else:
            i += 1
    events = []
    for s, e in runs:
        if e - s + 1 < min_frames:
            continue
        seg = errors[s:e + 1]
        k = int(np.argmax(seg))
        events.append(Event(start=s, end=e, peak=float(seg[k]), peak_frame=s + k))
    return events


def find_events(errors: np.ndarray, threshold: float, min_frames: int = MIN_EVENT_FRAMES,
                gap: int = 3, regularity_cut: float | None = None) -> list[Event]:
    """Abnormal events: runs of alarm frames (see alarm_frames), at least `min_frames` long."""
    return events_from_mask(alarm_frames(errors, threshold, regularity_cut), errors, min_frames, gap)
