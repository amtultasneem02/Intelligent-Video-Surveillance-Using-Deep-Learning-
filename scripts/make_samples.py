"""Turn a few UCSD Ped2 test clips into .mp4 files in testVideos/, to try the app with.

    python scripts/make_samples.py            # Test001, Test004, Test007
    python scripts/make_samples.py --all      # all 12 test clips
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ivs.dataset import clip_folders, find_ped2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()

    ped2 = find_ped2("data")
    folders = clip_folders(ped2 / "Test")
    if not args.all:
        folders = [f for f in folders if f.name in {"Test001", "Test004", "Test007"}]
    out = Path("testVideos")
    out.mkdir(exist_ok=True)
    for folder in folders:
        files = sorted(folder.glob("*.tif"))
        first = cv2.imread(str(files[0]))
        h, w = first.shape[:2]
        path = out / f"ped2_{folder.name.lower()}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        for f in files:
            writer.write(cv2.imread(str(f)))
        writer.release()
        print(f"Wrote {path} ({len(files)} frames)")


if __name__ == "__main__":
    main()
