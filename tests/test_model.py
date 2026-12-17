import os

import pytest
import torch

from model import Net


def test_output_shape():
    model = Net().eval()
    assert model(torch.randn(4, 1, 28, 28)).shape == (4, 10)


def test_return_maps_shapes():
    model = Net().eval()
    out, a1, a2 = model(torch.randn(2, 1, 28, 28), return_maps=True)
    assert a1.shape == (2, 32, 28, 28)
    assert a2.shape == (2, 64, 14, 14)


def test_eval_mode_is_deterministic():
    model = Net().eval()
    x = torch.randn(3, 1, 28, 28)
    assert torch.allclose(model(x), model(x))


@pytest.mark.skipif(not os.path.exists("mnist_cnn.pt"), reason="no trained weights here")
def test_trained_weights_load():
    model = Net()
    model.load_state_dict(torch.load("mnist_cnn.pt", map_location="cpu"))