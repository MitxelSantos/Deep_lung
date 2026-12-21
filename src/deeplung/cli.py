"""Comandos: check, folds y cubes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from deeplung.data.annotations import Finding, load_lndb, load_luna
from deeplung.data.privacy import PUBLIC, require_allowed
from deeplung.data.splits import load_lndb_folds, patient_folds
from deeplung.data.volume import read_mhd


def _scan_dir(root: Path, dataset: str) -> Path:
    return root / ("LUNA/Data" if dataset == "luna16" else "LNDB/Data")


def _findings(args, negatives: int = 0) -> list[Finding]:
    if args.dataset == "luna16":
        csvs = args.root / "LUNA/csv"
        return load_luna(csvs / "annotations.csv", csvs / "candidates_V2.csv", negatives, args.seed)
    if negatives:
        raise SystemExit("--negatives solo aplica a luna16; lndb ya incluye los suyos")
    return load_lndb(args.root / "LNDB/trainset_csv/trainNodules_gt.csv")


def _series(args) -> list[str]:
    folder = _scan_dir(args.root, args.dataset)
    series = sorted(p.stem for p in folder.glob("*.mhd"))
    if not series:
        raise SystemExit(f"No hay volúmenes en {folder}")
    return series


def check(args) -> None:
    """Valida cabeceras, tamaños y que cada nódulo caiga dentro de su volumen."""
    nodules = defaultdict(list)
    for f in _findings(args):
        if f.is_nodule:
            nodules[f.series_id].append(f.xyz)
    total = sum(map(len, nodules.values()))
    series = _series(args)
    missing = len(set(nodules) - set(series))
    rotated = outside = 0
    for name in series:
        volume = read_mhd(_scan_dir(args.root, args.dataset) / f"{name}.mhd")
        rotated += not np.allclose(volume.direction, np.eye(3), atol=1e-6)
        if name in nodules:
            vox = volume.world_to_voxel(nodules[name])
            limit = np.array(volume.array.shape[::-1]) - 1
            outside += int(((vox < 0) | (vox > limit)).any(axis=1).sum())
    print(f"estudios: {len(series)}")
    print(f"con orientación distinta de la identidad: {rotated}")
    print(f"nódulos: {total}, fuera del volumen: {outside}")
    print(f"estudios anotados sin volumen: {missing}")
    if outside or missing:
        raise SystemExit(1)


def folds(args) -> None:
    """Escribe el fold de cada paciente. Usa los oficiales si están disponibles."""
    series = _series(args)
    counts = Counter(f.patient_id for f in _findings(args) if f.is_nodule)
    if args.dataset == "lndb":
        assigned = load_lndb_folds(args.root / "LNDB/trainset_csv/trainFolds.csv")
    elif args.official:
        # Generado por scripts/descargar_externos.py a partir de los subconjuntos del reto.
        with open(args.official, newline="", encoding="utf-8") as f:
            assigned = {r["patient_id"]: int(r["fold"]) for r in csv.DictReader(f)}
    else:
        print("Aviso: folds generados, no los oficiales de LUNA16 (ver --official)")
        assigned = patient_folds({s: counts[s] for s in series}, args.n_folds, args.seed)
    if set(assigned) != set(series):
        raise SystemExit("Los folds no coinciden con los volúmenes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "patient_id", "fold"])
        writer.writerows([args.dataset, p, k] for p, k in sorted(assigned.items()))
    for k in sorted(set(assigned.values())):
        members = [p for p, fold in assigned.items() if fold == k]
        print(f"fold {k}: {len(members)} pacientes, {sum(counts[p] for p in members)} nódulos")


def cubes(args) -> None:
    """Guarda cubos en HU (int16), un archivo por estudio, y un índice."""
    by_series = defaultdict(list)
    for f in _findings(args, args.negatives):
        by_series[f.series_id].append(f)
    names = sorted(by_series)[: args.limit]
    out = args.out / args.dataset
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} no está vacía; usa otra carpeta de salida")
    out.mkdir(parents=True, exist_ok=True)

    def process(name: str) -> None:
        volume = read_mhd(_scan_dir(args.root, args.dataset) / f"{name}.mhd")
        stack = np.stack(
            [volume.sample_cube(f.xyz, args.size, args.spacing) for f in by_series[name]]
        )
        np.save(out / f"{name}.npy", np.rint(stack).clip(-32768, 32767).astype(np.int16))

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(process, names))

    # El índice se escribe al final: si existe, la extracción terminó.
    columns = "file position patient_id is_nodule diameter_mm agreement x y z spacing_mm"
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        for name in names:
            for i, item in enumerate(by_series[name]):
                writer.writerow(
                    [f"{name}.npy", i, item.patient_id, int(item.is_nodule), item.diameter_mm]
                    + [item.agreement, *item.xyz, args.spacing]
                )
    print(f"{sum(len(by_series[n]) for n in names)} cubos de {len(names)} estudios en {out}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="deeplung")
    commands = parser.add_subparsers(required=True)
    for function in (check, folds, cubes):
        p = commands.add_parser(function.__name__, help=function.__doc__)
        p.set_defaults(run=function)
        p.add_argument("dataset", choices=sorted(PUBLIC))
        p.add_argument("--root", type=Path, required=True, help="carpeta con LUNA/ y LNDB/")
        p.add_argument("--seed", type=int, default=0)
        if function is not check:
            p.add_argument("--out", type=Path, required=True)
        if function is folds:
            p.add_argument("--n-folds", type=int, default=10, help="solo para luna16")
            p.add_argument("--official", type=Path, help="CSV con los folds oficiales de luna16")
        if function is cubes:
            p.add_argument("--size", type=int, default=48, help="vóxeles por lado")
            p.add_argument("--spacing", type=float, default=1.0, help="mm por vóxel")
            p.add_argument("--negatives", type=int, default=0, help="negativos de luna16")
            p.add_argument("--limit", type=int, help="procesa solo los primeros estudios")
            p.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    require_allowed(PUBLIC[args.dataset])
    args.run(args)


if __name__ == "__main__":
    main()
