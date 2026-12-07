"""Fast checks that need no dataset and no trained model.  Run:  python -m pytest -q"""

import numpy as np
import pytest

from ivs.config import SIZE, WINDOW
from ivs.frames import make_windows, prepare_frame, window_starts
from ivs.scoring import find_events, fit_threshold, frame_errors, regularity, smooth


def test_prepare_frame_gray_and_colour():
    colour = np.full((240, 360, 3), 255, dtype=np.uint8)
    gray = np.zeros((100, 50), dtype=np.uint8)
    a, b = prepare_frame(colour), prepare_frame(gray)
    assert a.shape == b.shape == (SIZE, SIZE)
    assert a.dtype == np.float32
    assert a.max() == pytest.approx(1.0) and b.max() == 0.0


def test_prepare_frame_keeps_dark_pixels():
    # The first version clipped every below-average pixel to 0. A dark gradient must survive.
    grad = np.tile(np.linspace(0, 120, 300, dtype=np.uint8), (200, 1))
    out = prepare_frame(grad)
    assert len(np.unique(np.round(out, 3))) > 50


def test_window_starts_cover_the_end():
    assert window_starts(25, stride=4) == [0, 4, 8, 12, 15]
    assert window_starts(9) == []
    assert window_starts(10) == [0]


def test_make_windows_keeps_frame_order():
    # Frame t is filled with the value t. After windowing, axis 3 must run 0..9 in order and every
    # pixel of a time slice must hold that frame's value (numpy.resize used to scramble this).
    frames = np.stack([np.full((SIZE, SIZE), t, dtype=np.float32) for t in range(WINDOW + 3)])
    x = make_windows(frames, [0, 3])
    assert x.shape == (2, SIZE, SIZE, WINDOW, 1)
    for k in range(WINDOW):
        assert np.all(x[0, :, :, k, 0] == k)
        assert np.all(x[1, :, :, k, 0] == k + 3)


class EchoModel:
    """Stands in for the network: 'rebuilds' frames perfectly except a planted bright square."""

    def predict(self, x, verbose=0):
        y = x.copy()
        y[:, :40, :40, :, :] = 0.0
        return y


def test_frame_errors_find_the_odd_frames():
    frames = np.zeros((30, SIZE, SIZE), dtype=np.float32)
    frames[12:16, :40, :40] = 1.0  # something unusual in frames 12 to 15
    err = frame_errors(EchoModel(), frames, stride=1)
    assert err.shape == (30,)
    assert err[12:16].min() > 0
    assert err[:12].max() == 0 and err[16:].max() == 0


def test_regularity_and_smooth():
    e = np.array([1, 1, 5, 1], dtype=np.float32)
    r = regularity(e)
    assert r.max() == 1.0 and r.min() == 0.0 and r[2] == 0.0
    s = smooth(np.array([0, 0, 9, 0, 0], dtype=np.float32), k=3)
    assert s.shape == (5,) and s[2] == pytest.approx(3.0)


def test_threshold_and_events():
    rng = np.random.default_rng(0)
    normal = rng.normal(1.0, 0.1, 5000)
    th = fit_threshold(normal, 99)
    assert 1.1 < th.value < 1.4
    errors = np.ones(100)
    errors[20:30] = 5    # a real event
    errors[50] = 5       # a single noisy frame, ignored
    errors[70:74] = 5    # two runs with a short gap join into one event
    errors[76:80] = 5
    events = find_events(errors, th.value, min_frames=5, gap=3)
    assert [(e.start, e.end) for e in events] == [(20, 29), (70, 79)]
    assert events[0].seconds(10.0) == (2.0, 3.0)


def test_model_shapes():
    keras = pytest.importorskip("keras")
    from ivs.model import build_stae

    m = build_stae()
    assert m.input_shape == (None, SIZE, SIZE, WINDOW, 1)
    assert m.output_shape == (None, SIZE, SIZE, WINDOW, 1)
    y = m.predict(np.random.rand(1, SIZE, SIZE, WINDOW, 1).astype("float32"), verbose=0)
    assert 0.0 <= y.min() and y.max() <= 1.0


def test_alarm_rule_needs_both_tests():
    from ivs.scoring import alarm_frames

    # A busy scene: every frame is above the learned threshold, but only frames 40 to 49 stand out.
    busy = np.full(100, 2.0)
    busy[40:50] = 4.0
    assert alarm_frames(busy, 1.0, None).all()                     # threshold alone flags everything
    assert np.flatnonzero(alarm_frames(busy, 1.0, 0.5)).tolist() == list(range(40, 50))
    # A calm scene: the least regular frames are still below the threshold, so nothing alarms.
    calm = np.full(100, 0.5)
    calm[40:50] = 0.6
    assert not alarm_frames(calm, 1.0, 0.5).any()
    assert find_events(busy, 1.0, regularity_cut=0.5)[0].start == 40


class WarmupModel:
    """Rebuilds every frame perfectly except the first 3 of each window, like a ConvLSTM warming up."""

    def predict(self, x, verbose=0):
        y = x.copy()
        y[:, :, :, :3, :] = 1.0 - x[:, :, :, :3, :]
        return y


def test_window_warmup_is_left_out():
    frames = np.zeros((30, SIZE, SIZE), dtype=np.float32)
    for stride in (1, 2, 5):
        err = frame_errors(WarmupModel(), frames, stride=stride)
        assert err.shape == (30,) and err.max() == 0.0
