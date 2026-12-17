import numpy as np
import torch

from attack import fgsm
from model import MEAN, STD, Net


def make_model():
    torch.manual_seed(0)
    return Net().eval()


def make_image(seed):
    return np.random.RandomState(seed).rand(28, 28).astype(np.float32)


def test_zero_eps_changes_nothing():
    arr = make_image(0)
    adv, _ = fgsm(make_model(), arr, 0.0)
    assert np.allclose(adv, arr)


def test_perturbation_is_bounded_by_eps():
    arr = make_image(1)
    adv, _ = fgsm(make_model(), arr, 0.1)
    assert np.abs(adv - arr).max() <= 0.1 + 1e-6


def test_output_stays_in_pixel_range():
    arr = make_image(2)
    adv, _ = fgsm(make_model(), arr, 0.3)
    assert adv.min() >= 0.0 and adv.max() <= 1.0


def test_returns_the_models_own_prediction():
    model = make_model()
    arr = make_image(3)
    _, label = fgsm(model, arr, 0.1)
    x = (torch.from_numpy(arr)[None, None] - MEAN) / STD
    assert label == model(x).argmax(1).item()