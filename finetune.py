import glob
import os
import random
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms

from train import Net

MEAN, STD = 0.1307, 0.3081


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


def acc_tensors(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def acc_loader(model, dl):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in dl:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def main():
    random.seed(0)
    torch.manual_seed(0)

    x, y = load_corrections()
    if x is None or len(x) < 20:
        print("Need at least ~20 saved drawings in corrections/ (aim for 150+).")
        return
    print(f"{len(x)} saved drawings found")

    # hold out 20% of your drawings so the improvement is measured on unseen ones
    idx = torch.randperm(len(x))
    n_val = max(1, len(x) // 5)
    xv, yv = x[idx[:n_val]], y[idx[:n_val]]
    xt, yt = x[idx[n_val:]], y[idx[n_val:]]

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    mnist_train = datasets.MNIST("data", train=True, download=True, transform=tf)
    mnist_test = datasets.MNIST("data", train=False, download=True, transform=tf)
    test_dl = DataLoader(mnist_test, batch_size=1000)

    model = Net()
    model.load_state_dict(torch.load("mnist_cnn.pt", map_location="cpu"))

    b_mnist = acc_loader(model, test_dl)
    b_mine = acc_tensors(model, xv, yv)
    print(f"BEFORE  mnist test: {b_mnist:.4f}   your held-out drawings: {b_mine:.4f}")

    # training mix: your drawings (repeated 10x) + 10k random MNIST images
    mine = [(xt[i], int(yt[i])) for i in range(len(xt))] * 10
    subset = Subset(mnist_train, random.sample(range(len(mnist_train)), 10000))
    train_dl = DataLoader(ConcatDataset([mine, subset]), batch_size=64, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    for epoch in range(1, 4):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        print(f"epoch {epoch} done")

    a_mnist = acc_loader(model, test_dl)
    a_mine = acc_tensors(model, xv, yv)
    print(f"AFTER   mnist test: {a_mnist:.4f}   your held-out drawings: {a_mine:.4f}")

    if a_mine >= b_mine and a_mnist > b_mnist - 0.003:
        if not os.path.exists("mnist_cnn_base.pt"):
            shutil.copy("mnist_cnn.pt", "mnist_cnn_base.pt")
        torch.save(model.state_dict(), "mnist_cnn.pt")
        print("saved: mnist_cnn.pt updated (original kept as mnist_cnn_base.pt)")
    else:
        print("no improvement, keeping the original weights")


if __name__ == "__main__":
    main()