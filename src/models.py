"""Definisi arsitektur model PyTorch untuk KopiScan (CNN Custom & MobileNetV2)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """Dua lapis Conv2D + BatchNorm + ReLU diikuti MaxPooling2D."""

    def __init__(self, in_ch: int, out_ch: int, dropout_2d: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        if dropout_2d > 0.0:
            layers.append(nn.Dropout2d(p=dropout_2d))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    """Arsitektur CNN kustom (4 blok konvolusi + GAP) dari nol."""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout_2d=0.0),
            ConvBlock(32, 64, dropout_2d=0.0),
            ConvBlock(64, 128, dropout_2d=0.15),
            ConvBlock(128, 256, dropout_2d=0.20),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.45),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_mobilenetv2(num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    """Membangun MobileNetV2 dengan classification head khusus 5 kelas daun kopi."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.40),
        nn.Linear(in_features, 256, bias=False),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.30),
        nn.Linear(256, num_classes),
    )
    return model


def get_target_conv_layer(model: nn.Module, model_key: str) -> nn.Module:
    """Mengembalikan layer konvolusi terakhir untuk visualisasi Grad-CAM."""
    if model_key == "MobileNetV2":
        return model.features[-1]
    # Untuk CustomCNN: Conv2d kedua di blok konvolusi ke-4
    return model.features[-1].block[3]
