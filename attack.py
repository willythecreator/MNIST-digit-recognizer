import torch 
import torch.nn.functional as F

MEAN, STD = 0.1307, 0.3081

# arr: 28x28 float array in 0..1. Returns (adversial array, original predicted class)
def fgsm(model, arr, eps):
    x = torch.from_numpy(arr).float()[None, None].clone().requires_grad_(True)
    out = model((x - MEAN) / STD)
    label = out.argmax(1)
    loss = F.cross_entropy(out, label)
    (g,) = torch.autograd.grad(loss, x)
    adv = (x + eps * g.sign()).clamp(0, 1)
    return adv.detach()[0, 0].numpy(), int(label.itemm())

if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    from train import Net

    model = Net()
    model.load_state_dict(torch.load("mnist_cnn.pt", map_location="cpu"))

    ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
    dl = DataLoader(ds, batch_size=1000)

    print("eps accuracy under FGSM")
    for eps in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
        correct = 0
        for x, y in dl:
            x = x.clone().requires_grad_(True)
            loss = F.cross_entropy(model((x - MEAN)/ STD), y)
            (g,) = torch.autograd.grad(loss, x)
            adv = (x + eps * g.sign()).clamp(0, 1)
            with torch.no_grad():
                correct += (model((adv - MEAN) / STD).argmax(1) == y).sum().item()
        print(f"{eps:.2f} {correct / len(ds):.4f}")