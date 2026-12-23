"""Cubos extraídos con ``deeplung cubes``, listos para entrenar."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class CubeSet:
    hu: np.ndarray  # (N, D, H, W) en int16
    is_nodule: np.ndarray
    patients: np.ndarray
    datasets: np.ndarray

    def __len__(self) -> int:
        return len(self.is_nodule)


def patient_key(dataset: str, row: dict) -> str:
    """Clave del paciente para la partición.

    Un conjunto derivado (por ejemplo, negativos difíciles de LUNA16) declara en la columna
    ``patient_dataset`` de qué conjunto son sus pacientes, para que un mismo paciente caiga
    siempre en el mismo fold.
    """
    return f"{row.get('patient_dataset') or dataset}/{row['patient_id']}"


def load_cubes(root: str | Path, datasets: Sequence[str], size: int) -> CubeSet:
    """Carga en memoria el centro de cada cubo, de ``size`` vóxeles por lado."""
    hu, labels, patients, sources = [], [], [], []
    for dataset in datasets:
        folder = Path(root) / dataset
        by_file = defaultdict(list)
        with open(folder / "index.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                by_file[row["file"]].append(row)
        for name, rows in by_file.items():
            stack = np.load(folder / name, mmap_mode="r")
            start, odd = divmod(stack.shape[-1] - size, 2)
            if start < 0 or odd:
                raise ValueError(f"No se puede centrar un cubo de {size} en {stack.shape[-1]}")
            center = slice(start, start + size)
            for row in rows:
                hu.append(np.array(stack[int(row["position"]), center, center, center]))
                labels.append(row["is_nodule"] == "1")
                patients.append(patient_key(dataset, row))
                sources.append(dataset)
    return CubeSet(np.stack(hu), np.array(labels), np.array(patients), np.array(sources))


def center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    start = (x.shape[-1] - size) // 2
    s = slice(start, start + size)
    return x[..., s, s, s]


def augment(x: torch.Tensor, size: int, generator: torch.Generator) -> torch.Tensor:
    """Desplaza, refleja y rota 90 grados cada cubo de (N, 1, D, H, W) al azar.

    Se aplica en cada época y solo al entrenamiento, así que nunca hay copias en la prueba.
    """
    margin = x.shape[-1] - size
    draws = torch.randint(0, 2**31 - 1, (len(x), 7), generator=generator).tolist()
    out = []
    for cube, (dz, dy, dx, fz, fy, fx, turn) in zip(x, draws, strict=True):
        z, y, w = (d % (margin + 1) for d in (dz, dy, dx))
        cube = cube[:, z : z + size, y : y + size, w : w + size]
        flips = [axis for axis, f in ((1, fz), (2, fy), (3, fx)) if f % 2]
        out.append(torch.rot90(torch.flip(cube, flips), turn % 4, dims=(2, 3)))
    return torch.stack(out)
