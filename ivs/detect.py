"""Analyse one video: frame errors, alarms and abnormal events.

    python -m ivs.detect path/to/video.mp4

Used by the app (app.py) and usable on its own from the command line.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import MIN_EVENT_FRAMES, MODEL_FILE, REGULARITY_CUT, THRESHOLD_FILE
from .frames import Video, read_video
from .scoring import Event, Threshold, alarm_frames, find_events, frame_errors, regularity, smooth


@dataclass
class Analysis:
    video: Video
    errors: np.ndarray          # smoothed reconstruction error per frame
    regularity: np.ndarray      # 1 = most normal moment of this video
    threshold: float
    regularity_cut: float | None = REGULARITY_CUT
    events: list[Event] = field(default_factory=list)

    @property
    def abnormal(self) -> np.ndarray:
        return alarm_frames(self.errors, self.threshold, self.regularity_cut)

    def recompute(self, threshold: float, regularity_cut: float | None, min_frames: int = MIN_EVENT_FRAMES) -> None:
        """Apply new alarm settings without scoring the video again."""
        self.threshold, self.regularity_cut = threshold, regularity_cut
        self.events = find_events(self.errors, threshold, min_frames=min_frames, regularity_cut=regularity_cut)

    def events_table(self) -> list[dict]:
        rows = []
        for i, e in enumerate(self.events, 1):
            a, b = e.seconds(self.video.fps)
            rows.append({
                "event": i,
                "start_s": round(a, 2),
                "end_s": round(b, 2),
                "length_s": round(b - a, 2),
                "start_frame": e.start,
                "end_frame": e.end,
                "peak_frame": e.peak_frame,
                "peak_error": round(e.peak, 6),
                "times_threshold": round(e.peak / self.threshold, 2) if self.threshold > 0 else None,
            })
        return rows


def analyse(model, video: Video, threshold: float, stride: int = 2, min_frames: int = MIN_EVENT_FRAMES,
            regularity_cut: float | None = REGULARITY_CUT, progress=None) -> Analysis:
    raw = frame_errors(model, video.frames, stride=stride, progress=progress)
    err = smooth(raw)
    result = Analysis(video=video, errors=err, regularity=regularity(err), threshold=threshold)
    result.recompute(threshold, regularity_cut, min_frames)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--model", default=str(MODEL_FILE))
    ap.add_argument("--threshold-file", default=str(THRESHOLD_FILE))
    ap.add_argument("--threshold", type=float, default=None, help="override the saved threshold")
    ap.add_argument("--cut", type=float, default=REGULARITY_CUT,
                    help="regularity below which a frame can alarm (0 to 1; higher = more alarms)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--csv", default=None, help="write the events to this CSV file")
    args = ap.parse_args(argv)

    from .model import load

    model = load(args.model)
    th = args.threshold if args.threshold is not None else Threshold.load(args.threshold_file).value
    result = analyse(model, read_video(args.video), th, stride=args.stride, regularity_cut=args.cut)
    rows = result.events_table()
    print(f"{len(result.errors)} frames at {result.video.fps:.1f} fps, threshold {th:.6f}, {len(rows)} abnormal events")
    for r in rows:
        print(f"  event {r['event']}: {r['start_s']}s to {r['end_s']}s (peak {r['times_threshold']}x threshold)")
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
