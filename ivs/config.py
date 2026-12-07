"""Settings shared by training, evaluation and the app. Change them in one place only."""

from pathlib import Path

# Every frame is resized to SIZE x SIZE grayscale, as in the original paper.
SIZE = 227

# The model looks at WINDOW consecutive frames at a time.
WINDOW = 10

# Where the trained model and its threshold are saved.
MODEL_DIR = Path("model")
MODEL_FILE = MODEL_DIR / "stae.keras"
THRESHOLD_FILE = MODEL_DIR / "threshold.json"

# Where downloaded datasets go (never committed to git).
DATA_DIR = Path("data")

# Default frame-error percentile of normal footage used as the alarm threshold.
THRESHOLD_PERCENTILE = 99.0

# An alarm must last at least this many frames, so single noisy frames don't raise alarms.
MIN_EVENT_FRAMES = 5

# A frame raises an alarm only if it is also among the least regular moments of its video:
# regularity (1 = most normal moment, 0 = least normal) below this value.
REGULARITY_CUT = 0.5
