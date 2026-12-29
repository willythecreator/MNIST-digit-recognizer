import os

import numpy as np
import torch

from model import MEAN, STD, Net

OUT = "cpp"
N_SAMPLES = 100

# Fold a BatchNorm layer into the conv before it (valid in eval model)
def fuse(conv, bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * scale.view(-1, 1, 1, 1)
    b = (conv.bias - bn.running_mean) * scale + bn.bias
    return w, b

def main():
    from torchvision import datasets, transforms

    os.makedirs(OUT, exist_ok=True)
    model = Net()
    model.load_state_dict(torch.load("mnist_cnn.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        w1, b1 = fuse(model.conv1, model.bn1)
        w2, b2 = fuse(model.conv2, model.bn2)
        tensors = [w1, b1, w2, b2,
                   model.fc1.weight, model.fc1.bias,
                   model.fc2.weight, model.fc2.bias]
        flat = torch.cat([t.reshape(-1) for t in tensors]).numpy().astype("<f4")
    flat.tofile(os.path.join(OUT, "weights.bin"))
    print(f"weights.bin: {flat.size} floats")

    # test samples plus PyTorch's logits, so the C++ port can be checked against them
    ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
    xs = torch.stack([ds[i][0] for i in range(N_SAMPLES)]) # N x 1 x 28 x 28, values 0..1
    with torch.no_grad():
        logits = model((xs - MEAN) / STD)

    rec = np.dtype([("x", "<f4", (784,)), ("logits", "<f4", (10,)), ("label", "<i4")])
    arr = np.zeros(N_SAMPLES, dtype=rec)
    arr["x"] = xs.reshape(N_SAMPLES, 784).numpy()
    arr["logits"] = logits.numpy()
    arr["label"] = [ds[i][1] for i in range(N_SAMPLES)]
    arr.tofile(os.path.join(OUT, "samples.bin"))
    print(f"samples.bin: {N_SAMPLES} samples")

if __name__ == "__main__":
    main()