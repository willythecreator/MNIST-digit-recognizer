import numpy as np
from PIL import Image


def preprocess(img):
    """Turn the drawn image into an MNIST-style 28x28 array (white on black)."""
    bbox = img.getbbox()
    if bbox is None:
        return None

    img = img.crop(bbox)
    w, h = img.size
    scale = 20.0 / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, ((28 - img.width) // 2, (28 - img.height) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0

    total = arr.sum()
    ys, xs = np.indices(arr.shape)
    cy = (ys * arr).sum() / total
    cx = (xs * arr).sum() / total
    arr = np.roll(arr, (int(round(13.5 - cy)), int(round(13.5 - cx))), axis=(0, 1))
    return arr