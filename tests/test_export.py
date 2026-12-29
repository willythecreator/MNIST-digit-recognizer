import torch
import torch.nn.functional as F

from export_weights import fuse
from model import Net


def test_fused_conv_matches_conv_plus_bn():
    torch.manual_seed(0)
    model = Net().eval()
    # give batchnorm non-trivial statistics so the test is meaningful
    for bn in (model.bn1, model.bn2):
        bn.running_mean.uniform_(-1, 1)
        bn.running_var.uniform_(0.5, 2)
        bn.weight.data.uniform_(0.5, 1.5)
        bn.bias.data.uniform_(-0.5, 0.5)

    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        want = model.bn1(model.conv1(x))
        w, b = fuse(model.conv1, model.bn1)
        got = F.conv2d(x, w, b, padding=1)
    assert torch.allclose(want, got, atol=1e-5)