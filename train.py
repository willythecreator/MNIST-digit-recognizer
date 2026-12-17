import os
import random
import shutil

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms

from dataset import RandomThickness, load_corrections, split_corrections
from model import MEAN, STD, Net

EPOCHS = 15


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