"""Write the measured results into README.md (between the results markers).

    python -m ivs.evaluate --data data
    python scripts/readme_results.py

Reads results/ped2_results.json and results/training_history.csv.
"""

import argparse
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--how", default="on a CPU, every 3rd window, frame skips 1 and 2",
                help="how the model was trained, for the note under the table")
args = ap.parse_args()
root = Path(args.root)
r = json.loads((root / "results/ped2_results.json").read_text())
hist = list(csv.DictReader(open(root / "results/training_history.csv")))
epochs = len(hist)
a, t = r["app_rule"], r["threshold_only"]
table = (
    "| Measure | Result |\n|---|---|\n"
    f"| Frame-level AUC | **{r['auc_regularity']:.3f}** |\n"
    f"| Equal error rate (EER) | {r['eer_regularity'] * 100:.1f}% |\n"
    "\n"
    "| Alarms | App rule (threshold + regularity < "
    f"{r['regularity_cut']:g}) | Threshold alone |\n|---|---|---|\n"
    f"| Test clips with something abnormal that raised a correct event | **{a['clips_caught']}** | {t['clips_caught']} |\n"
    f"| Events that were wrong (no abnormal frame in them) | {a['false_events']} of {a['events']} | {t['false_events']} of {t['events']} |\n"
    f"| Abnormal frames caught | {a['caught_abnormal_frames'] * 100:.1f}% | {t['caught_abnormal_frames'] * 100:.1f}% |\n"
    f"| Normal frames that raised an alarm | **{a['false_alarm_rate'] * 100:.1f}%** | {t['false_alarm_rate'] * 100:.1f}% |\n"
    f"| Alarm frames that were really abnormal | {a['alarm_precision'] * 100:.1f}% | {t['alarm_precision'] * 100:.1f}% |"
)
note = (
    f"These numbers are from the model in `model/`: {epochs} epochs on 14 normal clips, {args.how}. "
    "A longer run on a GPU with `notebooks/train_colab.ipynb` (every 2nd window, skips 1 to 3) should do better; "
    "after one, run this script again. "
    "For comparison, the paper reports an AUC of 0.874 and an EER of 12.0% on Ped2 (Chong and Tay 2017, Table 1). "
    "82% of the Ped2 test frames are abnormal, so the share of alarm frames that are really abnormal is high for "
    "any rule; the false-alarm rate and the clip count say more."
)
explain = (
    "- **AUC**: how well abnormal frames are ranked above normal ones (1.0 = perfect, 0.5 = guessing).\n"
    "- **EER**: the point where the false-alarm rate equals the miss rate (lower is better).\n"
    "- The alarm numbers use the app's alarm rule (below), with its default sensitivity. The regularity cut was\n"
    "  fixed before the test clips were scored, not tuned on them."
)
p = root / "README.md"
s = p.read_text()
start, end = "<!-- results:start (written by scripts/readme_results.py) -->", "<!-- results:end -->"
i, j = s.index(start) + len(start), s.index(end)
s = s[:i] + "\n" + table + "\n\n" + explain + "\n\n" + note + "\n" + s[j:]
p.write_text(s)
print(table)
print(note)
