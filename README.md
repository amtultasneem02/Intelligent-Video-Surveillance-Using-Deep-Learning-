# Intelligent Video Surveillance Using Deep Learning

Finds abnormal events in CCTV footage (a cyclist or a cart on a footpath, someone running, people where they
shouldn't be) without ever being shown an example of one. A **spatio-temporal autoencoder** learns what normal
footage of a camera looks like; moments it cannot rebuild well are flagged, with their start and end times.

![Regularity score on the UCSD Ped2 test clips](results/ped2_regularity.png)

## Results on UCSD Ped2

Frame-level results on the 12 test clips of UCSD Ped2 (2010 frames), the standard benchmark for this task.

<!-- results:start (written by scripts/readme_results.py) -->
| Measure | Result |
|---|---|
| Frame-level AUC | **0.824** |
| Equal error rate (EER) | 24.9% |

| Alarms | App rule (threshold + regularity < 0.5) | Threshold alone |
|---|---|---|
| Test clips with something abnormal that raised a correct event | **12 of 12** | 12 of 12 |
| Events that were wrong (no abnormal frame in them) | 3 of 36 | 0 of 13 |
| Abnormal frames caught | 63.0% | 98.6% |
| Normal frames that raised an alarm | **13.5%** | 84.5% |
| Alarm frames that were really abnormal | 95.5% | 84.2% |

- **AUC**: how well abnormal frames are ranked above normal ones (1.0 = perfect, 0.5 = guessing).
- **EER**: the point where the false-alarm rate equals the miss rate (lower is better).
- The alarm numbers use the app's alarm rule (below), with its default sensitivity. The regularity cut was
  fixed before the test clips were scored, not tuned on them.

These numbers are from the model in `model/`: 25 epochs on 14 normal clips, on a CPU, every 3rd window, frame skips 1 and 2. A longer run on a GPU with `notebooks/train_colab.ipynb` (every 2nd window, skips 1 to 3) should do better; after one, run this script again. For comparison, the paper reports an AUC of 0.874 and an EER of 12.0% on Ped2 (Chong and Tay 2017, Table 1). 82% of the Ped2 test frames are abnormal, so the share of alarm frames that are really abnormal is high for any rule; the false-alarm rate and the clip count say more.
<!-- results:end -->

| ROC curve | Training |
|---|---|
| ![ROC](results/ped2_roc.png) | ![Loss](results/training_loss.png) |

## How it works

```
video ─► frames: grayscale, 227x227, values 0..1
      ─► windows of 10 frames (227x227x10)
      ─► Conv3D 128 ─► Conv3D 64            spatial encoder (appearance)
      ─► ConvLSTM 64 ─► 32 ─► 64            temporal encoder/decoder (motion)
      ─► Conv3DTranspose 128 ─► 1           spatial decoder
      ─► rebuilt 10 frames
error per frame = how badly it was rebuilt ─► smoothed
      ─► alarm if error > learned threshold AND regularity < 0.5, for ≥ 5 frames = event
```

Trained on normal footage only, the network becomes good at rebuilding normal scenes and bad at rebuilding
anything unusual.

**Alarm rule.** A frame raises an alarm only if both are true:
1. its error is above the threshold learned from normal footage the model did not train on (99th percentile), and
2. it is one of the least regular moments of this video (regularity below 0.5, where 1 = the most normal moment).

The first test alone flags almost everything in a scene busier than the training footage (the Ped2 test
clips are); the second alone always flags something, even in a calm video. Together, a calm video gives no
alarms and a busy one gives alarms only at its strangest moments. Details, and answers to the usual questions: [docs/VIVA.md](docs/VIVA.md).

## Run the app (Windows)

1. Install **Python 3.10 to 3.14** (python.org, tick "Add to PATH").
2. Double-click **`run.bat`**. The first time it creates a `.venv` and installs the requirements (a few
   minutes), then the app opens in the browser.
3. Upload a CCTV video, or choose **Use a sample** (see below), and press **Analyse**.

The app shows the error and the regularity over time, a table of abnormal events with times (downloadable as
CSV), a thumbnail of each event, and a frame viewer. **Sensitivity** in the sidebar is the regularity cut
(higher = more alarms); **Advanced** scales or switches off the learned threshold. Changing them doesn't score
the video again.

The included model was trained on UCSD Ped2, a fixed camera above a walkway. It works best on similar footage;
for a different camera, train it on that camera's normal footage (below).

## Get the dataset and samples

```
python scripts/download_ucsd.py     # UCSD Ped2 into data/ (about 740 MB download)
python scripts/make_samples.py      # three test clips as .mp4 in testVideos/
```

## Train and evaluate

```
python -m ivs.train --data data                   # trains on Ped2 Train, saves model/ and the threshold
python -m ivs.evaluate --data data                # AUC, EER and graphs in results/
python -m ivs.detect testVideos/ped2_test001.mp4  # events of one video in the terminal
python -m ivs.train --data path\to\normal_videos  # your own camera: a folder of normal videos or frame folders
```

Training on a CPU is slow (about 6 minutes per epoch). For a full training run use the free GPU in Google Colab:
open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Colab and run the cells; it saves the model
to Google Drive.

## Tests

```
python -m pytest -q
```

They need no dataset and no trained model, and check the parts that were wrong in the first version (frame
order in windows, dark pixels kept, per-frame errors, threshold and events).

## Project layout

```
app.py                  the web app (Streamlit)
ivs/config.py           settings shared by everything
ivs/frames.py           reading frames and building model input
ivs/model.py            the spatio-temporal autoencoder
ivs/scoring.py          frame errors, regularity score, threshold, events
ivs/train.py            training
ivs/evaluate.py         benchmark on UCSD Ped2
ivs/detect.py           analyse one video
ivs/dataset.py          UCSD Ped2 clips and labels
scripts/                dataset download, sample videos
notebooks/              Colab training
model/                  trained model and its threshold
results/                measured results and graphs
docs/VIVA.md            how it works, likely questions
docs/CHANGES.md         what was fixed from the first version
legacy/                 the first version (Tkinter), kept for comparison
```

## Credits

- Method: Yong Shean Chong and Yong Haur Tay, "Abnormal Event Detection in Videos using Spatiotemporal
  Autoencoder", ISNN 2017 ([arXiv:1701.01546](https://arxiv.org/abs/1701.01546)).
- Dataset: V. Mahadevan, W. Li, V. Bhalodia and N. Vasconcelos, "Anomaly Detection in Crowded Scenes",
  CVPR 2010 ([UCSD Anomaly Detection Dataset](http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm)). The
  dataset is for research use and is not included in this repository.
- The first version of this project (in `legacy/`) was built from public example code for this paper. Version 2
  fixes its bugs and adds evaluation, a learned threshold and the app: see [docs/CHANGES.md](docs/CHANGES.md).

Developed by Amtul Tasneem as an RTRP project.
