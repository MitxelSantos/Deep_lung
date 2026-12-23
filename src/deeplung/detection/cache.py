"""Remuestrea cada estudio una sola vez a la rejilla del bundle y lo guarda en disco.

El bundle entrena con volúmenes ya remuestreados a 0,703125 x 0,703125 x 1,25 mm en RAS. Aquí se
usa la misma función que en la inferencia (``detect.resample_ras``, comprobada contra las
transformaciones del bundle), así entrenamiento e inferencia ven exactamente la misma imagen.

Por estudio se guardan:

- ``<id>.npy``: HU en int16 con ejes (x, y, z) RAS. Unos 150 MB por estudio.
- ``<id>.json``: la rejilla (inicio y paso en mm, LPS) y las cajas de los nódulos en vóxeles de
  esa rejilla, (x1, y1, z1, x2, y2, z2), cubos con lado igual al diámetro, como el bundle.

El .json se escribe al final: si existe, el estudio está completo. Si el proceso se corta,
al relanzarlo sigue con los que faltan.

Uso (PowerShell, en la carpeta del proyecto):
    python -m deeplung.detection.cache configs\\detector_luna_lndb.yaml --root D:\\ruta\\datos
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deeplung.detect import MONAI_SPACING, Grid, resample_ras
from deeplung.detection.datos import Study
from deeplung.progress import keep_awake, make_progress


def read_volume(path: Path):
    """Un .mhd, o la serie de TC más larga de una carpeta DICOM."""
    if path.suffix.lower() == ".mhd":
        from deeplung.data.volume import read_mhd

        return read_mhd(path)
    from deeplung.data.dicom import files_in, find_series, read_series

    series = find_series(files_in(path))
    if not series:
        raise ValueError(f"No hay series de TC en {path}")
    return read_series(series[0])


def world_to_grid(xyz, grid: Grid) -> np.ndarray:
    return (np.asarray(xyz, dtype=float) - grid.start) / grid.step


def boxes_in_grid(nodules, grid: Grid) -> np.ndarray:
    """Cubos de lado igual al diámetro, en vóxeles de la rejilla (x1, y1, z1, x2, y2, z2)."""
    if not nodules:
        return np.zeros((0, 6))
    n = np.asarray(nodules, dtype=float)
    center = world_to_grid(n[:, :3], grid)
    half = n[:, 3:4] / 2 / np.abs(grid.step)
    return np.concatenate([center - half, center + half], axis=1)


def preprocess(study: Study, out: Path, device: str = "cpu") -> dict:
    meta_file = out / f"{study.id}.json"
    if meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))
    hu, grid = resample_ras(read_volume(study.image), MONAI_SPACING, device)
    tmp = out / f"{study.id}.tmp.npy"
    np.save(tmp, hu.round().clamp(-32768, 32767).to(dtype=torch.int16).numpy())
    tmp.replace(out / f"{study.id}.npy")
    meta = {
        "id": study.id,
        "dataset": study.dataset,
        "patient": study.patient,
        "fold": study.fold,
        "start": grid.start.tolist(),
        "step": grid.step.tolist(),
        "shape": list(grid.shape),
        "boxes": np.round(boxes_in_grid(study.nodules, grid), 3).tolist(),
        "nodules": [list(n) for n in study.nodules],
        "ignored": [list(n) for n in study.ignored],
    }
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--root", type=Path, required=True, help="carpeta con LUNA/ y LNDB/")
    parser.add_argument("--limite", type=int, help="solo los primeros N estudios (pruebas)")
    args = parser.parse_args(argv)
    from deeplung.detection.entrenar import load_config, used_studies

    config = load_config(args.config)
    out = Path(config.cache)
    out.mkdir(parents=True, exist_ok=True)
    # Solo entrenamiento y validación: la prueba se evalúa sobre los volúmenes originales con
    # scripts/evaluar_detector.py, igual que el modelo publicado.
    groups = used_studies(config, args.root)
    studies = (groups["entrenamiento"] + groups["validacion"])[: args.limite]
    with keep_awake(), make_progress() as progress:
        task = progress.add_task("remuestreo", total=len(studies), info="")
        for study in studies:
            preprocess(study, out)
            progress.update(task, advance=1, info=study.id[-16:])
    print(f"{len(studies)} estudios en {out}")


if __name__ == "__main__":
    main()
