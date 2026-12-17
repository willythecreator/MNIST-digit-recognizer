import numpy as np
from PIL import Image


def mosaic(maps, rows, cols, pad=1):
    """Tile N small maps (N x H x W, values 0..1) into one image grid."""
    n, h, w = maps.shape
    out = np.zeros((rows * (h + pad) + pad, cols * (w + pad) + pad), dtype=np.float32)
    for i in range(n):
        r, c = divmod(i, cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        out[y:y + h, x:x + w] = maps[i]
    return out


def to_green(arr, scale):
    g = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    rgb = np.zeros(arr.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = g // 10
    rgb[..., 1] = g
    rgb[..., 2] = g // 5
    img = Image.fromarray(rgb, "RGB")
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)