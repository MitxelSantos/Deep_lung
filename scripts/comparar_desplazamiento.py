"""Compara el desplazamiento sistemático de las detecciones entre corridas del detector.

Para cada nódulo anotado toma la detección más cercana (si está a menos de un diámetro) y mide
el vector detección menos nódulo en RAS (mm): x hacia la derecha, y hacia adelante y z hacia
arriba. Ajusta ese desplazamiento contra el tamaño de la caja y cuenta cuántos nódulos quedan
dentro del radio. Solo usa los estudios que todas las corridas terminaron, para que la
comparación sea justa.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\comparar_desplazamiento.py outputs\\detector\\monai_fold0 `
        outputs\\detector\\monai_fold0_roi256
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deeplung import panel

LPS_TO_RAS = np.array([-1.0, -1.0, 1.0])


def offsets(run: panel.DetectorRun, nodules, series) -> pd.DataFrame:
    groups = dict(tuple(run.detections.groupby("seriesuid")))
    rows = []
    for uid in series:
        det = groups.get(uid)
        for center, diameter in zip(*nodules.get(uid, ([], [])), strict=True):
            if det is None:
                rows.append({"seriesuid": uid, "diámetro": diameter, "dentro": False})
                continue
            delta = det[["coordX", "coordY", "coordZ"]].to_numpy() - center
            j = int((delta**2).sum(axis=1).argmin())
            dist = float(np.sqrt((delta[j] ** 2).sum()))
            row = {"seriesuid": uid, "diámetro": diameter, "dentro": dist < diameter / 2}
            if dist < diameter:
                ras = delta[j] * LPS_TO_RAS
                size = det[["sizeX", "sizeY", "sizeZ"]].iloc[j].to_numpy(dtype=float)
                row |= {f"d{a}": ras[i] for i, a in enumerate("xyz")}
                row |= {f"caja {a}": size[i] for i, a in enumerate("xyz")}
            rows.append(row)
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame) -> dict:
    paired = table.dropna(subset=["dx"])
    out = {
        "nódulos": len(table),
        "dentro del radio": int(table["dentro"].sum()),
        "pares": len(paired),
    }
    for a in "xyz":
        slope, intercept = np.polyfit(paired[f"caja {a}"], paired[f"d{a}"], 1)
        out[f"media d{a} (mm)"] = round(float(paired[f"d{a}"].mean()), 2)
        out[f"d{a} / caja"] = round(float(slope), 3)
        out[f"d{a} fijo (mm)"] = round(float(intercept), 2)
    out["distancia media (mm)"] = round(
        float(np.sqrt(paired[["dx", "dy", "dz"]].pow(2).sum(axis=1)).mean()), 2
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+", help="Carpetas de corridas del detector")
    parser.add_argument("--out", type=Path, help="JSON donde guardar el resumen")
    args = parser.parse_args()

    runs = [panel.load_detector_run(p.name, p.parent) for p in args.runs]
    nodules, _ = panel.load_annotations()
    series = sorted(set.intersection(*(set(r.done) for r in runs)))
    print(f"{len(series)} estudios terminados en todas las corridas\n")
    if not series:
        raise SystemExit("Todavía no hay estudios en común; vuelve a correrlo más tarde.")

    result = {}
    for run in runs:
        roi = "x".join(map(str, run.config.get("roi", [])))
        result[f"{run.name} ({roi})"] = summary(offsets(run, nodules, series))
    table = pd.DataFrame(result)
    print(table.to_string())
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nGuardado en {args.out}")


if __name__ == "__main__":
    main()
