"""Volúmenes de TC con su geometría completa.

La orientación nunca se descarta. Ignorarla desplaza los nódulos en los estudios
rotados o invertidos (ver docs/hallazgos_tesis.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

AIR_HU = -1000.0
_DTYPES = {
    "MET_SHORT": "i2",
    "MET_USHORT": "u2",
    "MET_UCHAR": "u1",
    "MET_CHAR": "i1",
    "MET_INT": "i4",
    "MET_FLOAT": "f4",
    "MET_DOUBLE": "f8",
}


@dataclass(frozen=True)
class Volume:
    """Volumen con ejes (z, y, x). Origen y espaciado en orden (x, y, z), en mm.

    Las columnas de ``direction`` son los ejes x, y, z de la imagen en el mundo.
    """

    array: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    direction: np.ndarray

    def world_to_voxel(self, xyz) -> np.ndarray:
        """Convierte puntos (..., 3) del mundo a índices continuos (x, y, z)."""
        offset = np.asarray(xyz, dtype=float) - self.origin
        return offset @ np.linalg.inv(self.direction).T / self.spacing

    def voxel_to_world(self, ijk) -> np.ndarray:
        """Convierte índices (x, y, z) a coordenadas del mundo."""
        return (np.asarray(ijk, dtype=float) * self.spacing) @ self.direction.T + self.origin

    def sample_cube(self, center_xyz, size: int, spacing_mm: float = 1.0) -> np.ndarray:
        """Extrae un cubo (z, y, x) en HU, alineado con los ejes del mundo.

        Usa interpolación trilineal. Fuera del volumen devuelve aire (-1000 HU).
        """
        axis = (np.arange(size) - (size - 1) / 2) * spacing_mm
        gz, gy, gx = np.meshgrid(axis, axis, axis, indexing="ij")
        points = np.stack([gx, gy, gz], axis=-1) + np.asarray(center_xyz, dtype=float)
        vox = self.world_to_voxel(points)

        shape = np.array(self.array.shape[::-1])
        base = np.floor(vox).astype(int)
        # Solo se lee del disco la caja necesaria.
        lo = np.clip(base.min(axis=(0, 1, 2)), 0, shape)
        hi = np.clip(base.max(axis=(0, 1, 2)) + 2, 0, shape)
        if np.any(hi <= lo):
            return np.full((size,) * 3, AIR_HU, dtype=np.float32)
        box = self.array[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
        # Margen de aire para los vecinos que caen fuera del volumen.
        box = np.pad(np.asarray(box, dtype=np.float32), 1, constant_values=AIR_HU)
        limit = np.array(box.shape[::-1]) - 1

        frac = vox - base
        out = np.zeros((size,) * 3, dtype=np.float64)
        for corner in np.ndindex(2, 2, 2):
            step = np.array(corner)
            weight = np.prod(np.where(step == 1, frac, 1 - frac), axis=-1)
            idx = np.clip(base + step - lo + 1, 0, limit)
            out += weight * box[idx[..., 2], idx[..., 1], idx[..., 0]]
        return out.astype(np.float32)


def read_mhd_header(path: str | Path) -> dict[str, str]:
    header = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            header[key.strip()] = value.strip()
    return header


def read_mhd(path: str | Path) -> Volume:
    """Lee un .mhd con su .raw sin comprimir, mapeado en memoria y de solo lectura."""
    path = Path(path)
    header = read_mhd_header(path)
    if header.get("CompressedData", "False").lower() == "true":
        raise ValueError(f"{path.name}: los datos comprimidos no están soportados")
    if int(header["NDims"]) != 3:
        raise ValueError(f"{path.name}: se esperaba un volumen 3D")
    big_endian = header.get("BinaryDataByteOrderMSB", "False").lower() == "true"
    dtype = np.dtype(_DTYPES[header["ElementType"]]).newbyteorder(">" if big_endian else "<")
    size = [int(v) for v in header["DimSize"].split()]

    raw = path.parent / header["ElementDataFile"]
    expected = int(np.prod(size)) * dtype.itemsize
    if raw.stat().st_size != expected:
        raise ValueError(f"{raw.name}: tiene {raw.stat().st_size} bytes y se esperaban {expected}")

    def vector(key: str) -> np.ndarray:
        return np.array(header[key].split(), dtype=float)

    # MetaImage guarda un eje de la imagen por fila; aquí van por columna.
    direction = vector("TransformMatrix").reshape(3, 3).T
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-3):
        raise ValueError(f"{path.name}: la matriz de orientación no es ortonormal")
    array = np.memmap(raw, dtype=dtype, mode="r", shape=tuple(reversed(size)))
    return Volume(array, vector("Offset"), vector("ElementSpacing"), direction)


def window_hu(hu: np.ndarray, low: float = -1000.0, high: float = 600.0) -> np.ndarray:
    """Recorta HU y escala a [0, 1] con límites fijos.

    La tesis normalizaba cada corte por su mínimo y máximo, lo que borra la escala HU.
    """
    if high <= low:
        raise ValueError("high debe ser mayor que low")
    return ((np.clip(hu, low, high) - low) / (high - low)).astype(np.float32)
