"""ResNet 3D con preactivación, equivalente a las ResNet29 y ResNet164 de la tesis."""

from __future__ import annotations

import torch
from torch import nn


def _norm(channels: int) -> nn.BatchNorm3d:
    # Valores por defecto de Keras; el momento se define al revés en PyTorch.
    return nn.BatchNorm3d(channels, eps=1e-3, momentum=0.01)


class Bottleneck(nn.Module):
    def __init__(
        self, c_in: int, c_mid: int, c_out: int, stride: int, project: bool, preactivate: bool
    ):
        super().__init__()
        first = [_norm(c_in), nn.ReLU()] if preactivate else []
        self.residual = nn.Sequential(
            *first,
            nn.Conv3d(c_in, c_mid, 1, stride=stride),
            _norm(c_mid),
            nn.ReLU(),
            nn.Conv3d(c_mid, c_mid, 3, padding=1),
            _norm(c_mid),
            nn.ReLU(),
            nn.Conv3d(c_mid, c_out, 1),
        )
        self.shortcut = nn.Conv3d(c_in, c_out, 1, stride=stride) if project else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shortcut(x) + self.residual(x)


class PreActResNet3d(nn.Module):
    def __init__(self, blocks_per_stage: int, n_outputs: int = 1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, 16, 3, padding=1), _norm(16), nn.ReLU())
        blocks: list[nn.Module] = []
        c_in, c_mid = 16, 16
        for stage in range(3):
            c_out = 64 if stage == 0 else c_mid * 2
            for i in range(blocks_per_stage):
                first = i == 0
                blocks.append(
                    Bottleneck(
                        c_in,
                        c_mid,
                        c_out,
                        stride=2 if first and stage > 0 else 1,
                        project=first,
                        preactivate=not (first and stage == 0),
                    )
                )
                c_in = c_out
            c_mid = c_out
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(_norm(c_in), nn.ReLU())
        self.classifier = nn.Linear(c_in, n_outputs)
        for module in self.modules():
            if isinstance(module, nn.Conv3d | nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.head(self.blocks(self.stem(x)))
        # mean() tiene gradiente determinista en CUDA; AdaptiveAvgPool3d no.
        return self.classifier(features.mean(dim=(2, 3, 4)))
