import torch.nn as nn
import torch.nn.functional as F

MEAN, STD = 0.1307, 0.3081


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
        a1 = F.relu(self.bn1(self.conv1(x)))                    # 32 x 28 x 28
        a2 = F.relu(self.bn2(self.conv2(F.max_pool2d(a1, 2))))  # 64 x 14 x 14
        x = F.max_pool2d(a2, 2)
        out = self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))
        if return_maps:
            return out, a1, a2
        return out