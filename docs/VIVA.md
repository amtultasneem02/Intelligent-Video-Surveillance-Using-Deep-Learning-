# Understanding the project (for reviews, viva and interviews)

## In one minute

CCTV cameras record far more footage than people can watch. Abnormal events (a fight, a vehicle on a footpath,
someone running) are rare, so there is very little footage of them to learn from, and they can be anything.
So instead of learning "what is abnormal", the model learns **what normal looks like** for one camera, from
normal footage only. When it sees something it cannot rebuild well, that moment is flagged.

The model is a **spatio-temporal autoencoder**: it squeezes 10 consecutive frames into a small summary and
rebuilds them. Trained only on normal footage, it gets good at rebuilding normal scenes and bad at rebuilding
unusual ones. The rebuilding error per frame is the abnormality score.

## How it works, step by step

1. **Frames**: each frame is turned grayscale, resized to 227 x 227, and scaled to values 0 to 1
   (`ivs/frames.py: prepare_frame`). Grayscale is enough: motion and shape matter, colour mostly doesn't.
2. **Windows**: 10 consecutive frames form one input, shaped 227 x 227 x 10 (`make_windows`). A single frame
   can't show motion; 10 frames can.
3. **Spatial encoder**: two 3D convolution layers (11x11 then 5x5 filters) learn what things look like and
   shrink each frame from 227x227 to 26x26 with 64 features.
4. **Temporal encoder and decoder**: three ConvLSTM layers look across the 10 frames and learn how things
   normally move. ConvLSTM is an LSTM whose gates are convolutions, so it keeps the image layout while
   remembering over time.
5. **Spatial decoder**: two transposed convolutions grow it back to 227 x 227 x 10.
6. **Training**: the target is the input itself (that is what makes it an autoencoder). Loss = mean squared
   error between input and rebuilt frames. Only normal clips are used. Optimiser Adam, early stopping on a
   validation set of normal clips the model doesn't train on.
7. **Scoring**: every frame gets an error = average over all the windows that contain it
   (`ivs/scoring.py: frame_errors`), smoothed over 5 frames. The first 3 frames of each window are left
   out of that average: the ConvLSTM hasn't seen any motion yet there, so it rebuilds them worse. Without
   this, the start of every video looked unusual (up to 1.5x the normal error on held-out normal clips).
8. **Alarm**: a frame alarms when (a) its error is above the threshold, the 99th percentile of errors on
   held-out normal footage, and (b) its regularity in this video is below 0.5. Runs of at least 5 alarm
   frames become an **event** with a start and end time; very short blips are ignored.

## Numbers to know

- Input 227 x 227 x 10 grayscale, about 1.07 million parameters.
- Dataset: **UCSD Ped2** (CVPR 2010). A pedestrian walkway seen from above. 16 training clips with only normal
  walking (2550 frames), 12 test clips (2010 frames) where bikes, skateboards, carts or people on the grass
  appear. Frame labels come with the dataset.
- Metric: **frame-level AUC** (area under the ROC curve). 1.0 = perfect ranking of abnormal above normal
  frames, 0.5 = guessing. **EER** (equal error rate): the point where false alarms equal misses; lower is better.
  The paper reports AUC 87.4% and EER 12.0% on Ped2. Our measured numbers are in README.md.

## Likely questions

**Why an autoencoder and not a classifier?**
A classifier needs many labelled examples of every abnormal event. Abnormal footage is rare and unpredictable,
so we learn normal behaviour only (unsupervised / one-class learning) and treat anything far from it as abnormal.

**Why 3D convolutions plus ConvLSTM, not a normal CNN?**
A 2D CNN sees one still image; it can't tell walking from running. The convolutions capture appearance, the
ConvLSTM captures motion over the 10 frames. That combination is the paper's main idea.

**What is the regularity score?**
For one video: `1 - (e - min e) / (max e - min e)`. 1 = the most normal moment of that clip, 0 = the least.
It's used for the AUC benchmark (as in the paper). On its own it can't decide alarms, because it always puts
some frame at 0, even in a perfectly normal video. So the app needs both: error above the learned threshold
AND regularity below 0.5.

**How did you choose the threshold?**
From data: the 99th percentile of frame errors on normal clips kept out of training. The first version used a
hard-coded 0.00068, which only fits one model. In the app the user can make it more or less sensitive.

**Why not the threshold alone?**
We tried it. The Ped2 test scenes are busier than the training ones, so even their normal frames are rebuilt a
bit worse, and the threshold alone flagged most normal test frames as abnormal. Adding the regularity test
keeps only the moments that stand out within the video. The 0.5 cut was chosen before looking at the test
results, so the numbers in the README are not tuned to the test set.

**Why might it give false alarms?**
Anything the training footage never showed: lighting changes, a new camera angle, rain, crowds bigger than
usual. The model is specific to one camera and scene; a new camera needs its own normal footage and training.

**What are the limits?**
It says when something is unusual, not what it is or where in the frame. It needs a fixed camera. Small or
slow abnormal objects (a person walking on grass) are harder than fast ones (a bike).

**What did you change from the first version?**
See `docs/CHANGES.md`. The two most important: the frames were scrambled by `numpy.resize`, and the ConvLSTM
layers were reading image rows as time, so the "temporal" model never looked across frames. Both fixed, plus
a learned threshold, real evaluation, and a new app.

**How would you improve it further?**
Predict the next frame instead of rebuilding (future-frame prediction methods score higher on Ped2); add optical
flow as a second input; locate the abnormal region from the per-pixel error; run on live camera streams.

## The paper

Yong Shean Chong and Yong Haur Tay, "Abnormal Event Detection in Videos using Spatiotemporal Autoencoder",
International Symposium on Neural Networks (ISNN), 2017. arXiv:1701.01546.
