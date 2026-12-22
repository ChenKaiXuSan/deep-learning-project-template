"""Models. Register your own network in make_model()."""

import torch
import torch.nn as nn
import torchvision


class SimpleCNN(nn.Module):
    """A small CNN that trains quickly on a CPU."""

    def __init__(self, in_channels: int, num_classes: int, width: int = 16) -> None:
        super().__init__()
        layers = []
        for out_channels in (width, width * 2, width * 4):
            layers += [
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=(2, 3)))


def make_model(
    name: str, num_classes: int, in_channels: int = 3, pretrained: bool = False
) -> nn.Module:
    """Return a network that maps (B, C, H, W) to (B, num_classes) logits."""
    if name == "simple_cnn":
        return SimpleCNN(in_channels, num_classes)

    if name.startswith("resnet"):
        weights = "DEFAULT" if pretrained else None
        model = torchvision.models.get_model(name, weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        if in_channels != 3:
            # This layer starts from random weights even when pretrained is true.
            model.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        return model

    # TODO: add your own model here
    raise ValueError(f"unknown model: {name}")
