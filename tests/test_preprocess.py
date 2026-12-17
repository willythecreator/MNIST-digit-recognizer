import numpy as np
from PIL import Image, ImageDraw

from preprocess import preprocess


def blank():
    return Image.new("L", (280, 280), 0)


def test_blank_canvas_returns_none():
    assert preprocess(blank()) is None


def test_output_shape_and_range():
    img = blank()
    ImageDraw.Draw(img).line([140, 40, 140, 240], fill=255, width=20)
    arr = preprocess(img)
    assert arr.shape == (28, 28)
    assert arr.dtype == np.float32
    assert arr.min() >= 0.0 and arr.max() <= 1.0


def test_digit_is_centered_by_mass():
    img = blank()
    ImageDraw.Draw(img).line([20, 30, 90, 200], fill=255, width=20)#    off-center stroke
    arr = preprocess(img)
    ys, xs = np.indices(arr.shape)
    cy = (ys * arr).sum() / arr.sum()
    cx = (xs * arr).sum() / arr.sum()
    assert abs(cy - 13.5) < 1.0
    assert abs(cx - 13.5) < 1.0


def test_digit_fits_20px_box():
    img = blank()
    ImageDraw.Draw(img).line([140, 40, 140, 240], fill=255, width=20)
    arr = preprocess(img)
    rows = np.where((arr > 0.1).any(axis=1))[0]
    assert 18 <= rows.max() - rows.min() + 1 <= 22