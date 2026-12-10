import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.3)

    def forward(self, x, return_maps=False):
        a1 = F.relu(self.conv1(x)) # 32 x 28 x 28
        a2 = F.relu(self.conv2(F.max_pool2d(a1, 2))) # 64 x 14 x 14
        x = F.max_pool2d(a2, 2)
        out = self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))
        if return_maps:
            return out, a1, a2
        return out

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_tf = transforms.Compose([
        # augmentation helps with hand-drawn digits
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_ds = datasets.MNIST("data", train=True, download=True, transform=train_tf)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=test_tf)
    train_dl = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000)

    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 6):
        model.train()
        for x ,y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
        print(f"epoch {epoch}: test acc {correct / len(test_ds):.4f}")

    torch.save(model.state_dict(), "mnist_cnn.pt")

if __name__ == "__main__":
    main()