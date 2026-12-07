"""Measure how well the model works on the UCSD Ped2 test set.

    python -m ivs.evaluate --data data

Reports frame-level AUC and EER (the standard numbers in anomaly-detection papers) and, for the
alarm rule the app uses (learned threshold + regularity cut), how many abnormal frames were caught,
how many alarms were false, and how many abnormal clips raised at least one correct event.
Writes results/ped2_results.json, results/ped2_roc.png and results/ped2_regularity.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import MIN_EVENT_FRAMES, MODEL_FILE, REGULARITY_CUT, THRESHOLD_FILE


def equal_error_rate(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Where the false alarm rate equals the miss rate (lower is better)."""
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default=str(MODEL_FILE))
    ap.add_argument("--threshold", default=str(THRESHOLD_FILE))
    ap.add_argument("--limit", type=int, default=None, help="only the first N test clips (quick tests)")
    ap.add_argument("--cut", type=float, default=REGULARITY_CUT, help="regularity cut of the alarm rule")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    from .dataset import find_ped2, frame_labels, load_clips
    from .model import load
    from .scoring import Threshold, alarm_frames, events_from_mask, frame_errors, regularity, smooth

    ped2 = find_ped2(args.data)
    model = load(args.model)
    th = Threshold.load(args.threshold) if Path(args.threshold).exists() else None
    labels = frame_labels(ped2)
    clips = load_clips(ped2 / "Test", args.limit)

    per_clip = []
    all_y, all_abn, all_err = [], [], []
    for name, frames in clips:
        err = smooth(frame_errors(model, frames, stride=1))
        y = labels[name][:len(err)]
        abn = 1 - regularity(err)
        per_clip.append({"clip": name, "errors": err, "labels": y, "regularity": 1 - abn})
        all_y.append(y)
        all_abn.append(abn)
        all_err.append(err)
        print(f"{name}: {len(err)} frames, {int(y.sum())} abnormal")

    y = np.concatenate(all_y)
    abn = np.concatenate(all_abn)
    err = np.concatenate(all_err)
    results = {"clips": len(clips), "frames": int(len(y)), "abnormal_frames": int(y.sum())}
    if 0 < y.sum() < len(y):
        fpr, tpr, _ = roc_curve(y, abn)
        results["auc_regularity"] = float(roc_auc_score(y, abn))
        results["eer_regularity"] = equal_error_rate(fpr, tpr)
        results["auc_raw_error"] = float(roc_auc_score(y, err))
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, label=f"STAE (AUC {results['auc_regularity']:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="grey", label="chance")
        ax.set_xlabel("false alarm rate")
        ax.set_ylabel("abnormal frames caught")
        ax.set_title("UCSD Ped2, frame level")
        ax.legend(loc="lower right")
        fig.tight_layout()
        Path(args.out).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(args.out) / "ped2_roc.png", dpi=120)
        plt.close(fig)
    if th is not None:
        results["threshold"] = th.value
        results["regularity_cut"] = args.cut
        for name, cut in (("app_rule", args.cut), ("threshold_only", None)):
            stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "clips_with_abnormal": 0, "clips_caught": 0,
                     "events": 0, "false_events": 0}
            for c in per_clip:
                cy = c["labels"] == 1
                pred = alarm_frames(c["errors"], th.value, cut)
                stats["tp"] += int(np.sum(pred & cy))
                stats["fp"] += int(np.sum(pred & ~cy))
                stats["fn"] += int(np.sum(~pred & cy))
                stats["tn"] += int(np.sum(~pred & ~cy))
                events = events_from_mask(pred, c["errors"], MIN_EVENT_FRAMES)
                hits = [cy[e.start:e.end + 1].any() for e in events]
                stats["events"] += len(events)
                stats["false_events"] += hits.count(False)
                if cy.any():
                    stats["clips_with_abnormal"] += 1
                    stats["clips_caught"] += int(any(hits))
            tp, fp, fn, tn = stats["tp"], stats["fp"], stats["fn"], stats["tn"]
            results[name] = {
                "caught_abnormal_frames": tp / max(1, tp + fn),   # recall
                "false_alarm_rate": fp / max(1, fp + tn),
                "alarm_precision": tp / max(1, tp + fp),
                "clips_caught": f"{stats['clips_caught']} of {stats['clips_with_abnormal']}",
                "events": stats["events"],
                "false_events": stats["false_events"],
            }

    cols = 3
    rows = (len(per_clip) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.4 * rows), squeeze=False)
    for ax, c in zip(axes.flat, per_clip):
        t = np.arange(len(c["regularity"]))
        ax.plot(t, c["regularity"], color="#1f6f8b")
        ax.axhline(args.cut, color="grey", linestyle="--", linewidth=0.8)
        ax.fill_between(t, 0, 1, where=c["labels"] == 1, color="#e4572e", alpha=0.25, step="mid")
        ax.set_ylim(0, 1.02)
        ax.set_title(c["clip"], fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(per_clip):]:
        ax.axis("off")
    fig.suptitle("Regularity score (blue) vs real abnormal frames (red)", fontsize=11)
    fig.tight_layout()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(args.out) / "ped2_regularity.png", dpi=120)
    plt.close(fig)

    np.savez_compressed(Path(args.out) / "ped2_errors.npz",
                        **{c["clip"]: c["errors"] for c in per_clip},
                        **{c["clip"] + "_labels": c["labels"] for c in per_clip})
    (Path(args.out) / "ped2_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
