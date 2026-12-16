import glob
import os
import random
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms

MEAN, STD = 0.1307, 0.3081
EPOCHS = 15


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.3)

    def forward(self, x, return_maps=False):
        a1 = F.relu(self.bn1(self.conv1(x))) # 32 x 28 x 28
        a2 = F.relu(self.bn2(self.conv2(F.max_pool2d(a1, 2)))) # 64 x 14 x 14
        x = F.max_pool2d(a2, 2)
        out = self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))
        if return_maps:
            return out, a1, a2
        return out


class RandomThickness:
    """Randomly thicken or thin the strokes, like different brush sizes."""

    def __call__(self, img):
        r = random.random()
        if r < 0.25:
            return img.filter(ImageFilter.MaxFilter(3)) # thicker
        if r < 0.40:
            return img.filter(ImageFilter.MinFilter(3)) # thinner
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
    x = torch.from_numpy(np.stack(xs))[:, None] # N x 1 x 28 x 28
    y = torch.tensor(ys)
    return (x - MEAN) / STD, y


def split_corrections(x, y, frac=0.2, seed=0):
    """Same split every time: returns train x, y and held-out x, y."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(x), generator=g)
    n_val = max(1, int(len(x) * frac))
    return x[idx[n_val:]], y[idx[n_val:]], x[idx[:n_val]], y[idx[:n_val]]


def accuracy(model, dl, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total += len(yb)
    return correct / total


def accuracy_tensors(model, x, y, device):
    model.eval()
    with torch.no_grad():
        return (model(x.to(device)).argmax(1) == y.to(device)).float().mean().item()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0)
    torch.manual_seed(0)

    train_tf = transforms.Compose([
        RandomThickness(),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=10),
        transforms.RandomApply([transforms.ElasticTransform(alpha=50.0, sigma=4.0)], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])

    train_ds = datasets.MNIST("data", train=True, download=True, transform=train_tf)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=test_tf)

    parts = [train_ds]
    xv = yv = None
    x, y = load_corrections()
    if x is not None and len(x) >= 20:
        xt, yt, xv, yv = split_corrections(x, y)
        parts.append([(xt[i], int(yt[i])) for i in range(len(xt))] * 5)
        print(f"{len(xt)} of your drawings in training (x5), {len(xv)} held out")
    else:
        print("no corrections found (need 20+), training on MNIST only")

    train_dl = DataLoader(ConcatDataset(parts), batch_size=128, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000)

    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-3, steps_per_epoch=len(train_dl), epochs=EPOCHS)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            opt.step()
            sched.step()

        msg = f"epoch {epoch:2d}: mnist test {accuracy(model, test_dl, device):.4f}"
        if xv is not None:
            msg += f"   your held-out drawings {accuracy_tensors(model, xv, yv, device):.4f}"
        print(msg)

    # keep the old weights once, for the README comparison
    if os.path.exists("mnist_cnn.pt") and not os.path.exists("mnist_cnn_v1.pt"):
        shutil.copy("mnist_cnn.pt", "mnist_cnn_v1.pt")
    torch.save(model.state_dict(), "mnist_cnn.pt")
    print("saved mnist_cnn.pt")


if __name__ == "__main__":
    main()