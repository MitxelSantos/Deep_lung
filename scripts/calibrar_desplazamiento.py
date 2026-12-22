"""Corrige el sesgo de posición del detector, medido en estudios de entrenamiento.

Las detecciones del RetinaNet publicado de MONAI salen corridas hacia la derecha, adelante y
arriba (RAS), más cuanto más grande es la caja. El sesgo aparece igual en los estudios con
los que se entrenó el modelo, así que se mide allí, sin mirar las etiquetas de prueba:

1. En la corrida de calibración (subconjuntos 1 a 9) se ajusta, por eje,
   desplazamiento = pendiente * tamaño de caja + constante, con los nódulos que tienen una
   detección a menos de un diámetro.
2. Se resta esa corrección a cada detección de la corrida objetivo (subconjunto 0).
3. Se escribe una corrida nueva, que el panel y MLflow leen como cualquier otra, y se evalúa
   con la regla oficial de LUNA16.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\calibrar_desplazamiento.py outputs\\detector\\monai_calibracion `
        outputs\\detector\\monai_fold0
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from comparar_desplazamiento import LPS_TO_RAS, offsets  # noqa: E402
from evaluar_detector import evaluate  # noqa: E402

from deeplung import panel  # noqa: E402
from deeplung.tracking import log_detector_run  # noqa: E402


def fit(run: panel.DetectorRun, nodules) -> dict:
    """Pendiente y constante del desplazamiento en cada eje RAS (mm)."""
    paired = offsets(run, nodules, run.done).dropna(subset=["dx"])
    model = {}
    for axis in "xyz":
        slope, intercept = np.polyfit(paired[f"caja {axis}"], paired[f"d{axis}"], 1)
        model[axis] = {"pendiente": float(slope), "constante": float(intercept)}
    model["pares"] = len(paired)
    model["estudios"] = len(run.done)
    return model


def apply(detections, model: dict):
    out = detections.copy()
    for i, axis in enumerate("xyz"):
        shift_ras = model[axis]["pendiente"] * out[f"size{axis.upper()}"] + model[axis]["constante"]
        out[f"coord{axis.upper()}"] = (
            out[f"coord{axis.upper()}"] - shift_ras * LPS_TO_RAS[i]
        ).round(3)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("calibration", type=Path, help="Corrida en estudios de entrenamiento")
    parser.add_argument("target", type=Path, help="Corrida a corregir (subconjunto 0)")
    parser.add_argument("--out", type=Path, help="Carpeta de la corrida corregida")
    args = parser.parse_args()
    out = args.out or args.target.with_name(args.target.name + "_calibrado")

    nodules, _ = panel.load_annotations()
    calibration = panel.load_detector_run(args.calibration.name, args.calibration.parent)
    target = panel.load_detector_run(args.target.name, args.target.parent)
    overlap = set(calibration.done) & set(target.done)
    if overlap:
        raise SystemExit(
            f"{len(overlap)} estudios están en las dos corridas: la calibración no vale"
        )
    model = fit(calibration, nodules)

    out.mkdir(parents=True, exist_ok=True)
    apply(target.detections, model).to_csv(out / "detections.csv", index=False)
    for name in ("done.txt", "times.csv"):
        if (args.target / name).exists():
            shutil.copy(args.target / name, out / name)
    config = {
        **target.config,
        "calibracion": {"corrida": args.calibration.name, **model},
        "corregida_de": args.target.name,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    series = target.done
    metrics = {
        "fold": target.config.get("fold"),
        "roi": target.config.get("roi"),
        "calibracion": model,
        "all_scans": evaluate(series, out / "detections.csv", with_nodules_only=False),
        "scans_with_nodules": evaluate(series, out / "detections.csv", with_nodules_only=True),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log_detector_run(out)

    before = target.metrics["all_scans"] if target.metrics else {}
    after = metrics["all_scans"]
    print(json.dumps({"calibracion": model}, indent=2, ensure_ascii=False))
    print(f"\nCPM sin corregir: {before.get('cpm')}  IC {before.get('cpm_ci95')}")
    print(f"CPM corregido:    {after['cpm']}  IC {after['cpm_ci95']}")
    print(
        f"Nódulos encontrados: {before.get('detected_any_score')} -> "
        f"{after['detected_any_score']} de {after['nodules']}"
    )
    print("FROC corregido:", after["froc"])
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
