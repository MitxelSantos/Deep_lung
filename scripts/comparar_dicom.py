"""Compara el DICOM original de LIDC-IDRI con los .mhd de LUNA16 que salieron de él.

Primero, los volúmenes: para cada serie descargada con scripts/descargar_lidc.py lee los dos
formatos y mide si coinciden en tamaño, origen, espaciado, orientación y HU. Escribe una fila
por serie en <salida>/volumenes.csv con el fabricante, el modelo, el grosor de corte y los
nombres (nunca los valores) de los campos de identidad que conserve el DICOM.

Después, si se indican dos corridas del detector (una sobre .mhd y otra con --dicom), compara
sus detecciones estudio por estudio y escribe <salida>/detecciones.json.

Uso (PowerShell, en la carpeta del proyecto):
    # Volúmenes: lee los .mhd de <root>\\LUNA\\Data y el DICOM de data\\lidc_idri
    .venv\\Scripts\\python scripts\\comparar_dicom.py --root D:\\...\\Deep_Lung
    # Además, las detecciones de dos corridas
    .venv\\Scripts\\python scripts\\comparar_dicom.py --root D:\\...\\Deep_Lung `
        --corridas outputs\\detector\\monai_fold0 outputs\\detector\\monai_dicom_fold0
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from deeplung.progress import make_progress

FIELDS = [
    "seriesuid",
    "fabricante",
    "modelo",
    "cortes",
    "grosor_mm",
    "sintaxis",
    "misma_forma",
    "dif_origen_mm",
    "dif_espaciado_mm",
    "misma_orientacion",
    "dif_hu_max",
    "voxeles_distintos",
    "campos_identidad",
    "error",
]


def compare_volumes(mhd, dcm) -> dict:
    """Diferencias entre dos Volume; los HU se comparan corte a corte para no gastar RAM."""
    row = {"misma_forma": mhd.array.shape == dcm.array.shape}
    row["dif_origen_mm"] = float(np.abs(mhd.origin - dcm.origin).max())
    row["dif_espaciado_mm"] = float(np.abs(mhd.spacing - dcm.spacing).max())
    row["misma_orientacion"] = bool(np.allclose(mhd.direction, dcm.direction, atol=1e-4))
    if not row["misma_forma"]:
        row["dif_hu_max"], row["voxeles_distintos"] = None, None
        return row
    worst, different = 0, 0
    for a, b in zip(mhd.array, dcm.array, strict=True):
        diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
        worst = max(worst, int(diff.max()))
        different += int(np.count_nonzero(diff))
    row["dif_hu_max"] = worst
    row["voxeles_distintos"] = different
    return row


def header_info(folder: Path, uid: str) -> dict:
    """Equipo, grosor de corte, sintaxis de transferencia y campos de identidad de la serie."""
    import pydicom

    from deeplung.data import dicom

    series = [s for s in dicom.find_series(dicom.files_in(folder)) if s.uid == uid]
    if not series:
        raise ValueError("no hay una serie de TC con ese UID")
    ds = pydicom.dcmread(series[0].files[0], stop_before_pixels=True)
    return {
        "fabricante": str(ds.get("Manufacturer", "")),
        "modelo": str(ds.get("ManufacturerModelName", "")),
        "cortes": series[0].slices,
        "grosor_mm": float(ds.get("SliceThickness", "nan") or "nan"),
        "sintaxis": ds.file_meta.TransferSyntaxUID.name,
        "campos_identidad": ";".join(series[0].identifiers),
    }


def compare_runs(run_a: Path, run_b: Path, tolerance_mm: float = 0.01) -> dict:
    """Empareja las detecciones de dos corridas por estudio y mide cuánto difieren."""

    def load(run):
        out = defaultdict(list)
        with open(run / "detections.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                xyz = [float(r[k]) for k in ("coordX", "coordY", "coordZ")]
                out[r["seriesuid"]].append((*xyz, float(r["probability"])))
        return {uid: np.array(v) for uid, v in out.items()}

    a, b = load(run_a), load(run_b)
    common = sorted(set(a) & set(b))
    same_count, worst_mm, worst_score, identical = 0, 0.0, 0.0, 0
    for uid in common:
        da, db = a[uid], b[uid]
        if len(da) != len(db):
            continue
        same_count += 1
        if not len(da):
            identical += 1
            continue
        # El orden de salida puede cambiar: cada detección se empareja con la más cercana
        dist = np.linalg.norm(da[:, None, :3] - db[None, :, :3], axis=2)
        nearest = dist.argmin(axis=1)
        mm = float(dist.min(axis=1).max())
        score = float(np.abs(da[:, 3] - db[nearest, 3]).max())
        worst_mm, worst_score = max(worst_mm, mm), max(worst_score, score)
        identical += mm <= tolerance_mm
    return {
        "corrida_a": str(run_a),
        "corrida_b": str(run_b),
        "estudios_en_ambas": len(common),
        "mismo_numero_de_detecciones": same_count,
        "identicas_a_menos_de_mm": tolerance_mm,
        "estudios_identicos": identical,
        "max_dif_posicion_mm": round(worst_mm, 6),
        "max_dif_puntaje": round(worst_score, 8),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="carpeta con LUNA/ y LNDB/")
    parser.add_argument("--dicom", type=Path, default=Path("data/lidc_idri"))
    parser.add_argument("--salida", type=Path, default=Path("outputs/dicom"))
    parser.add_argument(
        "--corridas", type=Path, nargs=2, help="dos corridas del detector para comparar"
    )
    args = parser.parse_args()

    from deeplung.data.dicom import read_folder
    from deeplung.data.volume import read_mhd

    done = sorted(p.parent.name for p in args.dicom.glob("*/.completa.json"))
    if not done:
        raise SystemExit(f"No hay series completas en {args.dicom}; usa descargar_lidc.py")
    args.salida.mkdir(parents=True, exist_ok=True)
    rows = []
    with make_progress() as progress:
        task = progress.add_task("series", total=len(done), info="")
        for uid in done:
            row = {"seriesuid": uid, "error": ""}
            try:
                row |= header_info(args.dicom / uid, uid)
                mhd = read_mhd(args.root / "LUNA/Data" / f"{uid}.mhd")
                row |= compare_volumes(mhd, read_folder(args.dicom / uid, uid))
            except (OSError, ValueError) as error:
                row["error"] = str(error)
            rows.append(row)
            ok = row.get("dif_hu_max") == 0 and row.get("dif_origen_mm", 1) < 1e-3
            progress.update(task, advance=1, info=f"última: {'igual' if ok else 'DISTINTA'}")

    with open(args.salida / "volumenes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    same = [
        r
        for r in rows
        if not r["error"]
        and r["misma_forma"]
        and r["misma_orientacion"]
        and r["dif_hu_max"] == 0
        and r["dif_origen_mm"] < 1e-3
        and r["dif_espaciado_mm"] < 1e-3
    ]
    makers = defaultdict(int)
    for r in rows:
        makers[r.get("fabricante") or "?"] += 1
    summary = {
        "series": len(rows),
        "identicas": len(same),
        "con_error": sum(bool(r["error"]) for r in rows),
        "fabricantes": dict(sorted(makers.items())),
    }
    if args.corridas:
        summary["detecciones"] = compare_runs(*args.corridas)
        (args.salida / "detecciones.json").write_text(
            json.dumps(summary["detecciones"], indent=2), encoding="utf-8"
        )
    (args.salida / "resumen.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
