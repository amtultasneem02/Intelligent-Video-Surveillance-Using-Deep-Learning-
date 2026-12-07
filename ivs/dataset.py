"""UCSD Ped2 benchmark: clips and frame-level ground truth.

Dataset: Mahadevan et al., "Anomaly Detection in Crowded Scenes", CVPR 2010.
http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm (free for research use).

Ped2 shows a pedestrian walkway. Normal = people walking. Abnormal = bikes, skaters, carts,
people walking across the grass. Train clips contain only normal footage.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .frames import load_frame_folder


def find_ped2(root: str | Path) -> Path:
    """Locate the UCSDped2 folder somewhere under `root`."""
    root = Path(root)
    if root.name == "UCSDped2" and (root / "Train").is_dir():
        return root
    for p in root.rglob("UCSDped2"):
        if (p / "Train").is_dir() and (p / "Test").is_dir():
            return p
    raise FileNotFoundError(f"UCSDped2 not found under {root}. Run: python scripts/download_ucsd.py")


def clip_folders(split_dir: Path) -> list[Path]:
    """Train001, Train002, ... (skips the *_gt mask folders)."""
    return sorted(p for p in split_dir.iterdir() if p.is_dir() and re.fullmatch(r"(Train|Test)\d+", p.name))


def load_clips(split_dir: Path, limit: int | None = None) -> list[tuple[str, np.ndarray]]:
    folders = clip_folders(split_dir)[:limit]
    return [(f.name, load_frame_folder(f)) for f in folders]


def frame_labels(ped2: Path) -> dict[str, np.ndarray]:
    """Test clip name -> (T,) array, 1 = abnormal frame. Read from Test/UCSDped2.m (gt_frame ranges)."""
    test_dir = ped2 / "Test"
    m_file = test_dir / "UCSDped2.m"
    ranges = []
    for line in m_file.read_text().splitlines():
        found = re.search(r"gt_frame\s*=\s*\[(.*?)\]", line)
        if found:
            ranges.append(found.group(1))
    labels: dict[str, np.ndarray] = {}
    for folder, spec in zip(clip_folders(test_dir), ranges):
        n = sum(1 for p in folder.iterdir() if p.suffix.lower() in {".tif", ".tiff"})
        y = np.zeros(n, dtype=np.int8)
        # spec looks like "61:180" or "1:146, 150:180" (MATLAB, 1-based, inclusive)
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                a, b = (int(v) for v in part.split(":"))
            else:
                a = b = int(part)
            y[a - 1:b] = 1
        labels[folder.name] = y
    return labels
