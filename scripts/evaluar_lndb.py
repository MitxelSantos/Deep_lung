"""Evalúa el detector en LNDb (prueba externa), con y sin la corrección de posición.

LNDb (Pedrosa et al., 2019) son 236 TC de entrenamiento de un hospital de Portugal, leídas
por 1 a 3 radiólogos. El modelo de MONAI se entrenó con LUNA16, así que todos son externos.
Las anotaciones del conjunto de prueba de LNDb no son públicas.

Regla, la misma de LUNA16 para poder comparar (no es la métrica oficial del reto LNDb):

- Referencia: hallazgos marcados como nódulo (Nodule = 1) con diámetro de 3 mm o más,
  calculado del volumen anotado como el de una esfera equivalente.
- Ignorados: nódulos de menos de 3 mm y los «no nódulos» (Nodule = 0); una detección sobre
  ellos no suma ni resta.
- Acierto si la distancia al centro es menor que el radio; CPM con IC por bootstrap de
  pacientes (en LNDb cada TC es un paciente).

La variante «acuerdo >= 2» deja como referencia solo los nódulos que marcaron al menos dos
radiólogos (los demás pasan a ignorados), más parecida a LUNA16, que pide 3 de 4.

La corrección se ajusta en la corrida de calibración de LUNA16 (subconjuntos 1 a 9) y se
aplica sin mirar ninguna etiqueta de LNDb.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\evaluar_lndb.py --root D:\\ruta\\a\\los\\datos
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from calibrar_desplazamiento import apply, fit  # noqa: E402
from comparar_desplazamiento import offsets, summary  # noqa: E402

from deeplung import panel  # noqa: E402
from deeplung.evaluate import CPM_FP_RATES, cpm_interval, froc, match_scan  # noqa: E402
from deeplung.tracking import log_detector_run  # noqa: E402

SIZE_BINS = [(3, 6), (6, 10), (10, 20), (20, 100)]


def diameter_from_volume(volume):
    """Diámetro (mm) de la esfera con ese volumen (mm³); -1 si no hay volumen."""
    v = np.asarray(volume, dtype=float)
    d = np.cbrt(6 * np.clip(v, 0, None) / np.pi)
    return np.where(np.isfinite(v) & (v > 0), d, -1.0)


def load_lndb(csv: Path, min_agreement: int = 1):
    """Nódulos de referencia e ignorados por estudio, como los de LUNA16."""
    table = pd.read_csv(csv)
    table["seriesuid"] = table["LNDbID"].map(lambda i: f"LNDb-{int(i):04d}")
    table["diameter"] = diameter_from_volume(table["Volume"])
    reference = (
        (table["Nodule"] == 1) & (table["diameter"] >= 3) & (table["AgrLevel"] >= min_agreement)
    )
    out = []
    for subset in (table[reference], table[~reference]):
        groups = {}
        for uid, g in subset.groupby("seriesuid"):
            groups[uid] = (g[["x", "y", "z"]].to_numpy().tolist(), g["diameter"].tolist())
        out.append(groups)
    return out[0], out[1]


def evaluate(detections: pd.DataFrame, series, nodules, ignored) -> dict:
    groups = dict(tuple(detections.groupby("seriesuid")))
    scans, found = [], []
    for uid in series:
        det = groups.get(uid)
        xyz = det[["coordX", "coordY", "coordZ"]].to_numpy() if det is not None else []
        scores = det["probability"].to_numpy() if det is not None else []
        scans.append(
            match_scan(xyz, scores, *nodules.get(uid, ([], [])), *ignored.get(uid, ([], [])))
        )
        # qué nódulos se encuentran con algún puntaje, para el desglose por tamaño
        for center, diameter in zip(*nodules.get(uid, ([], [])), strict=True):
            hit = det is not None and bool(
                (((xyz - np.asarray(center)) ** 2).sum(axis=1) < (diameter / 2) ** 2).any()
            )
            found.append((diameter, hit))
    sens = froc(scans)
    low, high = cpm_interval({uid: [s] for uid, s in zip(series, scans, strict=True)})
    by_size = {}
    for lo, hi in SIZE_BINS:
        hits = [h for d, h in found if lo <= d < hi]
        by_size[f"{lo} a {hi} mm"] = {"nódulos": len(hits), "encontrados": int(sum(hits))}
    return {
        "scans": len(scans),
        "nodules": int(sum(s.n_nodules for s in scans)),
        "detected_any_score": int(sum(len(s.tp_scores) for s in scans)),
        "froc": {str(r): round(float(v), 4) for r, v in zip(CPM_FP_RATES, sens, strict=True)},
        "cpm": round(float(sens.mean()), 4),
        "cpm_ci95": [round(low, 4), round(high, 4)],
        "por_tamaño": by_size,
    }


def metrics_for(detections, series, csv) -> dict:
    out = {"dataset": "lndb", "regla": "LUNA16 (distancia < radio), referencia >= 3 mm"}
    for key, agreement in (("all_scans", 1), ("acuerdo_2", 2)):
        nodules, ignored = load_lndb(csv, agreement)
        out[key] = evaluate(detections, series, nodules, ignored)
    nodules, ignored = load_lndb(csv, 1)
    with_nodules = [s for s in series if s in nodules]
    out["scans_with_nodules"] = evaluate(detections, with_nodules, nodules, ignored)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="Carpeta con LNDB/")
    parser.add_argument("--run", type=Path, default=Path("outputs/detector/monai_lndb"))
    parser.add_argument(
        "--calibracion",
        type=Path,
        default=Path("outputs/detector/monai_calibracion"),
        help="Corrida de LUNA16 (subconjuntos 1 a 9) donde se mide el sesgo",
    )
    args = parser.parse_args()
    csv = args.root / "LNDB" / "trainset_csv" / "trainNodules_gt.csv"

    run = panel.load_detector_run(args.run.name, args.run.parent)
    series = run.done
    print(f"{len(series)} estudios de LNDb terminados")

    # 1. Sin corregir
    raw = metrics_for(run.detections, series, csv)
    (args.run / "metrics.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False), "utf-8")

    # 2. Sesgo de posición en LNDb, medido con sus propias etiquetas (solo para describirlo)
    nodules, _ = load_lndb(csv, 1)
    bias = summary(offsets(run, nodules, series))

    # 3. Corrección ajustada en LUNA16, sin etiquetas de LNDb
    luna_nodules, _ = panel.load_annotations()
    calibration = panel.load_detector_run(args.calibracion.name, args.calibracion.parent)
    model = fit(calibration, luna_nodules)
    out = args.run.with_name(args.run.name + "_calibrado")
    out.mkdir(parents=True, exist_ok=True)
    corrected = apply(run.detections, model)
    corrected.to_csv(out / "detections.csv", index=False)
    for name in ("done.txt", "times.csv"):
        if (args.run / name).exists():
            shutil.copy(args.run / name, out / name)
    config = {
        **run.config,
        "calibracion": {"corrida": args.calibracion.name, **model},
        "corregida_de": args.run.name,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    fixed = metrics_for(corrected, series, csv) | {"calibracion": model}
    (out / "metrics.json").write_text(json.dumps(fixed, indent=2, ensure_ascii=False), "utf-8")
    bias_after = summary(offsets(panel.load_detector_run(out.name, out.parent), nodules, series))

    log_detector_run(args.run)
    log_detector_run(out)

    resumen = {
        "sin corregir": raw,
        "corregido": fixed,
        "sesgo antes": bias,
        "sesgo después": bias_after,
    }
    (args.run / "resumen_lndb.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, m in (("Sin corregir", raw), ("Corregido", fixed)):
        a, b = m["all_scans"], m["acuerdo_2"]
        print(f"\n{name}")
        print(
            f"  CPM {a['cpm']} IC {a['cpm_ci95']}  "
            f"({a['detected_any_score']} de {a['nodules']} nódulos)"
        )
        print(f"  FROC {a['froc']}")
        print(
            f"  Acuerdo >= 2: CPM {b['cpm']} IC {b['cpm_ci95']}  "
            f"({b['detected_any_score']} de {b['nodules']})"
        )
        print(f"  Por tamaño: {a['por_tamaño']}")
    print("\nSesgo en LNDb antes:", bias)
    print("Sesgo en LNDb después:", bias_after)


if __name__ == "__main__":
    main()
