# RTRP: Intelligent Video Surveillance, status

Owner: Amtul Tasneem (amtultasneem02). Version 2 was rebuilt with Claude on 6 Dec 2026.
Antigravity: read this file first, then `README.md` and `docs/CHANGES.md`.

## Current

- Version 2 done: `ivs/` package, `app.py` (Streamlit), training, evaluation on UCSD Ped2, tests, docs.
- A model trained on CPU (25 epochs) is in `model/`, with its measured results in `results/` and README.md.
- Alarm rule: error above the learned threshold AND regularity below 0.5 (`ivs/scoring.py: alarm_frames`).

## Next

1. Tasneem: run it on the laptop (double-click `run.bat`) and try the app with the Ped2 samples
   (`python scripts/download_ucsd.py`, then `python scripts/make_samples.py`).
2. Optional, for better numbers: train on Colab (`notebooks/train_colab.ipynb`, T4 GPU), copy `stae.keras`,
   `threshold.json` and `results/` back into the repo, then run
   `python scripts/readme_results.py --how "on a Colab GPU, every 2nd window, frame skips 1 to 3"`
   to rewrite the results in README.md, check the app still works, commit.
3. Read `docs/VIVA.md` until you can explain every step without notes.

## Rules for Antigravity in this repo

- Run `python -m pytest -q` before saying a task is done.
- Every frame must go through `ivs/frames.py: prepare_frame`, and windows through `make_windows`.
- Don't commit `data/` or `testVideos/` (the dataset's licence is research use only).
- No italic text in the app or docs.
- Do not run `git commit`; Tasneem commits from her account.
