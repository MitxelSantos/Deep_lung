"""Modelos disponibles, elegidos por nombre desde la configuración."""

from torch import nn

from deeplung.models.resnet3d import PreActResNet3d


def build_model(name: str) -> nn.Module:
    """Devuelve una red que recibe (N, 1, D, H, W) y produce un logit por cubo."""
    if name == "resnet29":
        return PreActResNet3d(blocks_per_stage=3)
    if name == "resnet164":
        return PreActResNet3d(blocks_per_stage=18)
    raise ValueError(f"Modelo desconocido: {name}")
