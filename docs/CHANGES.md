# What changed from the first version (and why)

The first version (`legacy/Main_tkinter_original.py`) was a Tkinter app built on public example code for the
spatio-temporal autoencoder paper. Version 2 keeps the same idea and network, and fixes what made its results
unreliable.

## Bugs fixed

| # | First version | Problem | Now |
|---|---|---|---|
| 1 | `images.resize(width, color, height)` and `imagedump.resize(227, 227, 10)` | `numpy.resize` refills the array in memory order. It does not move axes, so the 10 frames of a window came out as scrambled stripes of pixels, in training and in testing. | `np.transpose(block, (1, 2, 0))` in `ivs/frames.py: make_windows`. A test checks frame order pixel by pixel. |
| 2 | ConvLSTM layers received `(batch, 26, 26, 10, 64)` | ConvLSTM2D reads the first axis as time, so it treated image rows as time and the 10 frames as image width. The "temporal" part never looked across frames. | `Permute` layers move the 10 frames to the time axis before the ConvLSTM layers and back after (`ivs/model.py`). |
| 3 | `(x - mean) / std`, then `np.clip(x, 0, 1)` | Every darker-than-average pixel became 0: about half of each image was thrown away. | Pixels scaled to [0, 1], output layer is a sigmoid, so input and output use the same range. |
| 4 | Training normalised with the whole dataset's mean, testing with each 10-frame window's own mean | Errors in testing were not comparable with training. | One function, `prepare_frame`, prepares every frame everywhere. |
| 5 | Preprocessing listed the chosen folder but read from `Dataset/` | Choosing any other folder failed or used the wrong images. | Training takes `--data` and reads from it. |
| 6 | `EarlyStopping(monitor='val_loss')` with no validation data; checkpoint watched `mean_squared_error` | Neither ever worked; training always ran its 5 epochs and the "best" model was never chosen. | Two normal clips are kept aside for validation; checkpoint and early stopping watch `val_loss`. |
| 7 | `metrics=['accuracy']` | Accuracy means nothing for rebuilding images. | Loss (mean squared error) only. |
| 8 | Alarm when `loss > 0.00068` | A fixed number that only fits one model and one way of computing the error. | The threshold is learned from normal footage the model did not train on (99th percentile of frame errors) and saved in `model/threshold.json`. A frame alarms only if it is also among the least regular moments of its video (regularity < 0.5), because the threshold alone flags most frames of a busier scene. |
| 9 | One label per 10-frame window, one frame skipped between windows, crash if no model was loaded | Coarse and fragile. | Error for every frame (overlapping windows averaged), smoothed; short blips under 5 frames are ignored; events have start and end times. |
| 10 | `from keras.preprocessing.image import ...`, unpinned requirements | Removed in Keras 3; a fresh install did not run. | Current TensorFlow/Keras 3, OpenCV for images, versions in `requirements.txt`. |

## Added

- Measured results on the UCSD Ped2 benchmark: frame-level AUC and EER, plus graphs (`python -m ivs.evaluate`).
- Data augmentation from the paper (also training on every 2nd and 3rd frame).
- A browser app (Streamlit): upload a video, see the error over time, a list of abnormal events with times,
  a CSV export, and a frame viewer. Sensitivity can be changed without scoring the video again.
- A Colab notebook to train on a free GPU.
- Tests (`python -m pytest -q`) that need no dataset.
