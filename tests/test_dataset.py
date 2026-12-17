import torch

from dataset import split_corrections


def make_data():
    x = torch.arange(100, dtype=torch.float32).view(100, 1, 1, 1)
    y = torch.arange(100)
    return x, y


def test_split_sizes_and_no_overlap():
    x, y = make_data()
    xt, yt, xv, yv = split_corrections(x, y, frac=0.2)
    assert len(xv) == 20 and len(xt) == 80
    assert set(yt.tolist()).isdisjoint(set(yv.tolist()))


def test_split_is_reproducible():
    x, y = make_data()
    a = split_corrections(x, y)
    b = split_corrections(x, y)
    assert torch.equal(a[3], b[3])