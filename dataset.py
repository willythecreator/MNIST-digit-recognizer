import glob
import os
import random

import numpy as np
import torch
from PIL import Image, ImageFilter

from model import MEAN, STD


class RandomThickness:
    """Randomly thicken or thin the strokes, like different brush sizes."""

    def __call__(self, img):
        r = random.random()
        if r < 0.25:
            return img.filter(ImageFilter.MaxFilter(3))   # thicker
        if r < 0.40:
            return img.filter(ImageFilter.MinFilter(3))   # thinner
        return img


def load_corrections(folder="corrections"):
    xs, ys = [], []
    for label in range(10):
        for path in glob.glob(os.path.join(folder, str(label), "*.png")):
            img = Image.open(path).convert("L")
            xs.append(np.asarray(img, dtype=np.float32) / 255.0)
            ys.append(label)
    if not xs:
        return None, None
    x = torch.from_numpy(np.stack(xs))[:, None]      # N x 1 x 28 x 28
    y = torch.tensor(ys)
    return (x - MEAN) / STD, y


def split_corrections(x, y, frac=0.2, seed=0):
    """Same split every time: returns train x, y and held-out x, y."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(x), generator=g)
    n_val = max(1, int(len(x) * frac))
    return x[idx[n_val:]], y[idx[n_val:]], x[idx[:n_val]], y[idx[:n_val]]