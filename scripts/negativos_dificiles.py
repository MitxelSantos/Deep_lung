"""Extrae cubos de negativos difíciles: falsos positivos del detector en estudios de entrenamiento.

La ResNet29 de la fase 1 aprendió con negativos fáciles (candidatos genéricos de LUNA16) y no
sirve para filtrar los errores del detector, que son vasos y cicatrices que parecen nódulos.
Este script toma las detecciones del detector en estudios de los subconjuntos 1 a 9 (la corrida
``monai_negativos``), les aplica la corrección de posición fija y guarda un cubo por cada
detección que no está cerca de ningún nódulo ni de ningún hallazgo ignorado.

Reglas para no mezclar entrenamiento y prueba:

- Solo usa estudios de los subconjuntos 1 a 9; se niega a usar los del subconjunto 0.
- Cada cubo lleva ``patient_dataset=luna16``, así el paciente cae en el mismo fold que sus
  cubos de LUNA16 y la partición por paciente no cambia.
- Una detección es negativa solo si su centro queda a más de 1,5 radios de todo nódulo
  anotado y a más de 5 mm (o 1,5 radios) de todo hallazgo ignorado.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\negativos_dificiles.py --root D:\\ruta\\a\\los\\datos
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from deeplung import analysis, panel  # noqa: E402
from deeplung.data.volume import read_mhd  # noqa: E402
from deeplung.progress import make_progress  # noqa: E402

COLUMNS = (
    "file position patient_id patient_dataset is_nodule diameter_mm agreement x y z spacing_mm "
    "probability"
).split()


def far_from(xyz: np.ndarray, centers, diameters, factor: float, floor_mm: float) -> np.ndarray:
    """True para cada punto lejos de todos los centros (radio * factor, al menos floor_mm)."""
    if not centers:
        return np.ones(len(xyz), dtype=bool)
    c = np.asarray(centers, dtype=float)
    r = np.maximum(np.asarray(diameters, dtype=float) / 2 * factor, floor_mm)
    dist = np.linalg.norm(xyz[:, None, :] - c[None, :, :], axis=2)
    return (dist > r[None, :]).all(axis=1)


def hard_negatives(detections: pd.DataFrame, nodules: dict, ignored: dict) -> pd.DataFrame:
    """Detecciones (ya corregidas) que no tocan ningún nódulo ni hallazgo ignorado."""
    keep = np.zeros(len(detections), dtype=bool)
    for uid, rows in detections.groupby("seriesuid").indices.items():
        xyz = detections.iloc[rows][["coordX", "coordY", "coordZ"]].to_numpy(dtype=float)
        n_xyz, n_d = nodules.get(uid, ([], []))
        i_xyz, i_d = ignored.get(uid, ([], []))
        keep[rows] = far_from(xyz, n_xyz, n_d, 1.5, 0.0) & far_from(xyz, i_xyz, i_d, 1.5, 5.0)
    return detections[keep].reset_index(drop=True)


def test_subset_series() -> set[str]:
    """Estudios del subconjunto 0 (prueba): nunca deben entrar al entrenamiento.

    Sin la lista de folds oficiales no hay cómo comprobarlo, así que el script se detiene.
    """
    folds = panel.ROOT / "data/external/luna16/official_folds.csv"
    local = panel.ROOT / "outputs/detector/monai_fold0/done.txt"
    if not folds.exists():
        raise SystemExit(f"Falta {folds}: sin ella no se puede excluir el subconjunto 0")
    with open(folds, newline="", encoding="utf-8") as f:
        out = {r["patient_id"] for r in csv.DictReader(f) if r["fold"] == "0"}
    if local.exists():
        out |= set(local.read_text().split())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="Carpeta con LUNA/ y LNDB/")
    parser.add_argument("--run", type=Path, default=Path("outputs/detector/monai_negativos"))
    parser.add_argument("--out", type=Path, default=Path("outputs/cubes48/luna16_dificiles"))
    parser.add_argument("--size", type=int, default=48, help="vóxeles por lado, como los demás")
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} no está vacía; usa otra carpeta de salida")
    run = panel.load_detector_run(args.run.name, args.run.parent)
    forbidden = set(run.done) & test_subset_series()
    if forbidden:
        raise SystemExit(f"{len(forbidden)} estudios de la corrida son del subconjunto 0")

    correction = analysis.load_correction()
    if correction is None:
        raise SystemExit(f"Falta {analysis.CORRECTION}")
    detections = analysis.apply_correction(run.detections, correction)
    detections = detections[detections.seriesuid.isin(run.done)]
    nodules, ignored = panel.load_annotations()
    negatives = hard_negatives(detections, nodules, ignored)
    print(
        f"{len(detections)} detecciones, {len(negatives)} negativos difíciles "
        f"({(negatives.probability >= 0.5).sum()} con puntaje de 0,5 o más)"
    )

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    groups = negatives.groupby("seriesuid").indices
    progress = make_progress()
    with progress:
        task = progress.add_task("Cubos", total=len(groups), info="")
        for uid, idx in groups.items():
            volume = read_mhd(args.root / "LUNA" / "Data" / f"{uid}.mhd")
            part = negatives.iloc[idx]
            xyz = part[["coordX", "coordY", "coordZ"]].to_numpy(dtype=float)
            stack = np.stack([volume.sample_cube(c, args.size, 1.0) for c in xyz])
            np.save(args.out / f"{uid}.npy", np.rint(stack).clip(-32768, 32767).astype(np.int16))
            for i, (c, p) in enumerate(zip(xyz, part.probability, strict=True)):
                rows.append([f"{uid}.npy", i, uid, "luna16", 0, "", "", *c, 1.0, p])
            progress.update(task, advance=1, info=uid[-12:])

    # El índice se escribe al final: si existe, la extracción terminó.
    with open(args.out / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(f"{len(rows)} cubos de {len(groups)} estudios en {args.out}")


if __name__ == "__main__":
    main()
