import os

import numpy as np
import torch

from model import Net

OUT = os.path.join("docs", "model.onnx")


class WithMaps(torch.nn.Module):
    """Wrapper so the exported graph returns the logits plus both conv activation maps."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out, a1, a2 = self.net(x, return_maps=True)
        return out, a1, a2


def main():
    os.makedirs("docs", exist_ok=True)
    net = Net()
    net.load_state_dict(torch.load("mnist_cnn.pt", map_location="cpu"))
    net.eval()
    model = WithMaps(net).eval()

    torch.onnx.export(
        model, torch.zeros(1, 1, 28, 28), OUT,
        input_names=["input"], output_names=["logits", "a1", "a2"],
        opset_version=17, dynamo=False,
    )
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")

    # onnxruntime must agree with PyTorch
    import onnxruntime as ort

    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    worst = 0.0
    for _ in range(5):
        x = torch.rand(1, 1, 28, 28)
        with torch.no_grad():
            want = model(x)[0].numpy()
        got = sess.run(["logits"], {"input": x.numpy()})[0]
        worst = max(worst, float(np.abs(want - got).max()))
    print(f"max logit difference vs PyTorch: {worst:.2e}")


if __name__ == "__main__":
    main()