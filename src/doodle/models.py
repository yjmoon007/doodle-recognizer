"""The three models we compare. All take a batch of shape (B, 1, 28, 28) and return (B, n_classes) logits."""
import torch.nn as nn


class MLP(nn.Module):
    """Baseline: flatten the image and use fully connected layers (no notion of neighbouring pixels)."""

    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    """Two conv layers + pooling, similar to the HW1 CNN."""

    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14 -> 7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def conv_block(c_in, c_out):
    """Two 3x3 convs with batch norm, then 2x2 max pooling."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2),
    )


class DeepCNN(nn.Module):
    """Three conv blocks (6 conv layers) with batch norm and dropout."""

    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),    # 28 -> 14
            conv_block(32, 64),   # 14 -> 7
            conv_block(64, 128),  # 7 -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {"mlp": MLP, "small_cnn": SmallCNN, "deep_cnn": DeepCNN}


def build_model(name, n_classes):
    return MODELS[name](n_classes)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
