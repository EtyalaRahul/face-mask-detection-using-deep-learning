# model.py
import torch
import torch.nn as nn
from config import IMG_SIZE

class SimpleANN(nn.Module):
    """
    ANN / MLP: flatten the image and run through dense layers
    """
    def __init__(self, num_classes=3, input_size=None):
        super().__init__()
        if input_size is None:
            input_size = IMG_SIZE * IMG_SIZE * 3
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),

            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    """
    Small CNN for image classification
    """
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        flattened = 128 * (IMG_SIZE // 8) * (IMG_SIZE // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_model_by_arch(arch, num_classes):
    arch = arch.lower()
    if arch in ("ann", "mlp", "fc"):
        return SimpleANN(num_classes=num_classes)
    if arch in ("cnn", "conv"):
        return SimpleCNN(num_classes=num_classes)
    raise ValueError(f"Unknown architecture: {arch}")
