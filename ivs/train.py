"""Train the autoencoder on normal footage and learn the alarm threshold.

Examples:
    python -m ivs.train --data data                 # UCSD Ped2 (after scripts/download_ucsd.py)
    python -m ivs.train --data my_normal_videos     # a folder of your own normal videos or frame folders
    python -m ivs.train --data data --epochs 2 --limit 2   # quick smoke test

Outputs: model/stae.keras, model/threshold.json, results/training_loss.png, results/training_history.csv
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np

from .config import MODEL_FILE, THRESHOLD_FILE, THRESHOLD_PERCENTILE, WINDOW
from .frames import IMAGE_EXTS, load_frame_folder, make_windows, read_video, window_starts

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}


def collect_clips(path: str | Path, limit: int | None = None) -> list[tuple[str, np.ndarray]]:
    """Normal training clips from UCSD Ped2, a folder of frame folders, or a folder of videos."""
    path = Path(path)
    from .dataset import clip_folders, find_ped2

    try:
        ped2 = find_ped2(path)
        folders = clip_folders(ped2 / "Train")[:limit]
        return [(f.name, load_frame_folder(f)) for f in folders]
    except FileNotFoundError:
        pass

    clips: list[tuple[str, np.ndarray]] = []
    for p in sorted(path.iterdir()):
        if limit is not None and len(clips) >= limit:
            break
        if p.is_dir() and any(c.suffix.lower() in IMAGE_EXTS for c in p.iterdir()):
            clips.append((p.name, load_frame_folder(p)))
        elif p.suffix.lower() in VIDEO_EXTS:
            clips.append((p.stem, read_video(p).frames))
    if not clips:
        raise FileNotFoundError(f"No training footage found in {path}")
    return clips


def expand_with_skips(clips, skips: list[int]):
    """Data augmentation from the paper: also use every 2nd and 3rd frame, i.e. faster motion."""
    out = []
    for name, frames in clips:
        for k in skips:
            sub = frames[::k]
            if len(sub) >= WINDOW:
                out.append((f"{name}@{k}", sub))
    return out


def make_sequence(clips, stride: int, batch_size: int, shuffle: bool):
    import keras

    index = [(ci, s) for ci, (_, frames) in enumerate(clips) for s in window_starts(len(frames), stride)]

    class Windows(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.index = list(index)
            if shuffle:
                random.shuffle(self.index)

        def __len__(self):
            return max(1, (len(self.index) + batch_size - 1) // batch_size)

        def __getitem__(self, i):
            items = self.index[i * batch_size:(i + 1) * batch_size]
            x = np.concatenate([make_windows(clips[ci][1], [s]) for ci, s in items])
            return x, x

        def on_epoch_end(self):
            if shuffle:
                random.shuffle(self.index)

    return Windows(), len(index)


def plot_history(history: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["loss"], label="training")
    if "val_loss" in history:
        ax.plot(history["val_loss"], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("reconstruction error (MSE)")
    ax.set_title("Training the autoencoder")
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="UCSD dataset folder, or a folder of normal videos / frame folders")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2, help="frames between training windows")
    ap.add_argument("--skips", default="1,2,3", help="frame skips for augmentation, e.g. 1,2,3")
    ap.add_argument("--val-clips", type=int, default=2, help="normal clips kept aside for validation and the threshold")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N clips (quick tests)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--percentile", type=float, default=THRESHOLD_PERCENTILE)
    ap.add_argument("--out", default=str(MODEL_FILE))
    ap.add_argument("--results", default="results", help="where the loss graph and history go")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="continue from the model already saved at --out")
    ap.add_argument("--threshold-only", action="store_true",
                    help="don't train: recompute the threshold for the model already saved at --out")
    args = ap.parse_args(argv)

    import keras

    random.seed(args.seed)
    np.random.seed(args.seed)
    keras.utils.set_random_seed(args.seed)

    from .model import build_stae

    clips = collect_clips(args.data, args.limit)
    n_val = min(args.val_clips, max(0, len(clips) - 1))
    train_clips, val_clips = clips[:len(clips) - n_val], clips[len(clips) - n_val:]
    skips = [int(s) for s in args.skips.split(",") if s.strip()]
    print(f"Clips: {len(train_clips)} for training, {len(val_clips)} for validation ({sum(len(f) for _, f in clips)} frames)")

    train_seq, n_train = make_sequence(expand_with_skips(train_clips, skips), args.stride, args.batch, shuffle=True)
    val_seq, n_val_w = (make_sequence(val_clips, args.stride, args.batch, shuffle=False) if val_clips else (None, 0))
    print(f"Windows: {n_train} training, {n_val_w} validation")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.threshold_only:
        from .model import load

        save_threshold(load(out), val_clips or train_clips, args.percentile, out)
        return
    monitor = "val_loss" if val_seq is not None else "loss"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(out), monitor=monitor, save_best_only=True),
        keras.callbacks.EarlyStopping(monitor=monitor, patience=5, restore_best_weights=True),
        # min_delta: the loss is about 0.001, so the default (0.0001) would count real progress as none.
        keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=2, min_lr=1e-6, min_delta=1e-6),
    ]
    if args.resume and out.exists():
        from .model import load

        print(f"Resuming from {out}")
        model = load(out)
    else:
        model = build_stae(learning_rate=args.lr)
    hist = model.fit(train_seq, validation_data=val_seq, epochs=args.epochs, callbacks=callbacks, verbose=2)
    model.save(out)

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    csv_path = results / "training_history.csv"
    if args.resume and csv_path.exists():
        # Keep the earlier epochs so the graph shows the whole training run.
        with open(csv_path, newline="") as f:
            old = list(csv.DictReader(f))
        history = {k: [float(r[k]) for r in old if r.get(k)] + v for k, v in history.items()}
    plot_history(history, results / "training_loss.png")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        keys = list(history)
        w.writerow(["epoch"] + keys)
        for i in range(len(history[keys[0]])):
            w.writerow([i + 1] + [history[k][i] for k in keys])

    # Threshold from normal footage the model did not train on (fall back to training clips).
    save_threshold(model, val_clips or train_clips, args.percentile, out)


def save_threshold(model, clips, percentile: float, out: Path) -> None:
    from .scoring import fit_threshold, frame_errors, smooth

    # Smoothed the same way as in the app and the evaluation, clip by clip.
    errs = np.concatenate([smooth(frame_errors(model, frames, stride=1)) for _, frames in clips])
    th = fit_threshold(errs, percentile)
    th_path = out.parent / Path(THRESHOLD_FILE).name
    th.save(th_path)
    print(f"Saved {out} and {th_path} (threshold {th.value:.6f} = {th.percentile:g}th percentile of {th.normal_frames} normal frames)")


if __name__ == "__main__":
    main()
