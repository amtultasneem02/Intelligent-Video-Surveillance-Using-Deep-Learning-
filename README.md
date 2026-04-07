# Intelligent Video Surveillance Using Deep Learning

This project implements an AI-driven video surveillance system to automatically identify and classify inappropriate content (abnormal activities) using Deep Learning. It utilizes a Spatial-Temporal AutoEncoder (STAE) model composed of 3D Convolutional and ConvLSTM layers to learn normal behaviors and highlight deviations (abnormalities).

## Requirements

Ensure you have Python 3.7+ installed. Install the necessary dependencies via:

```bash
pip install -r requirements.txt
```

## Running the Application

Double click on `run.bat` or run:
```bash
python Main.py
```

## Directory Structure
- `Main.py` - The main UI application
- `Dataset/` - Directory to put your training images
- `model/` - Directory where the trained `survey_model.h5` is saved
- `testVideos/` - Directory for test videos

## Workflow
1. **Upload Video Frames Dataset**: Select a folder containing your training image frames.
2. **Dataset Preprocessing**: Click to resize, grayscale, and normalize the images for training.
3. **Train Model**: Train the spatial-temporal autoencoder on the baseline normal data. The model is saved to `model/survey_model.h5`.
4. **Test Video Surveillance**: Upload a test video. The model predicts the layout frame by frame and compares it with actual input. Abnormal events reflect an abnormally high error rate.
