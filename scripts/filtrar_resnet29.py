"""Filtra los falsos positivos del detector con la ResNet29 entrenada en la fase 1.

El detector propone candidatos y la ResNet29 (la red de la tesis, reentrenada en PyTorch con
partición por paciente) mira un cubo de 24 mm alrededor de cada uno. Los dos puntajes se
combinan como p = p_detector^(1 - w) * p_resnet^w.

Para no hacer trampa:

- Cada estudio lo clasifica el modelo del fold en el que ese paciente era de prueba, así que
  la red nunca lo vio. Si el paciente no estaba en el entrenamiento, se promedian los 5.
- El peso w se elige en la corrida de calibración (subconjuntos 1 a 9 de LUNA16), no en la de
  prueba. Esa corrida se corrige antes con su propio ajuste de posición.

Los puntajes de la red se guardan en ``resnet29.csv`` dentro de cada corrida, para no
recalcularlos.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\filtrar_resnet29.py --root D:\\ruta\\a\\los\\datos `
        --run outputs\\detector\\monai_fold0_calibrado
"""

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from calibrar_desplazamiento import apply, fit  # noqa: E402
from evaluar_detector import evaluate as evaluate_luna  # noqa: E402

from deeplung import analysis, panel  # noqa: E402
from deeplung.data.cubes import patient_key as cube_patient_key  # noqa: E402
from deeplung.data.splits import patient_folds  # noqa: E402
from deeplung.data.volume import read_mhd  # noqa: E402
from deeplung.models import build_model  # noqa: E402
from deeplung.progress import make_progress  # noqa: E402
from deeplung.tracking import log_detector_run  # noqa: E402

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_CLF = "resnet29_patient_aug"


def patient_key(seriesuid: str) -> str:
    return f"lndb/{seriesuid}" if seriesuid.startswith("LNDb-") else f"luna16/{seriesuid}"


def classifier_folds(config: dict) -> dict[str, int]:
    """Repite la partición por paciente del entrenamiento a partir de los índices de cubos."""
    counts = Counter()
    for dataset in config["datasets"]:
        with open(Path(config["cubes"]) / dataset / "index.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = cube_patient_key(dataset, row)
                counts[key] += row["is_nodule"] == "1"
    return patient_folds(counts, config["n_folds"], config["seed"])


def check_folds(folds: dict[str, int], run: Path) -> None:
    """La partición reconstruida debe ser la misma que guardó el entrenamiento."""
    saved = pd.read_csv(run / "predictions.csv").drop_duplicates("patient")
    wrong = [p for p, f in zip(saved["patient"], saved["fold"], strict=True) if folds[p] != f]
    if wrong:
        raise SystemExit(f"{len(wrong)} pacientes cambiaron de fold: la partición no coincide")


def scan_path(root: Path, seriesuid: str) -> Path:
    folder = "LNDB/Data" if seriesuid.startswith("LNDb-") else "LUNA/Data"
    return root / folder / f"{seriesuid}.mhd"


@torch.no_grad()
def classify(detections: pd.DataFrame, root: Path, clf_run: Path, cache: Path) -> pd.Series:
    """Probabilidad de nódulo de la ResNet29 para cada detección (fuera de fold)."""
    xyz_all = detections[["coordX", "coordY", "coordZ"]].to_numpy(dtype=float)
    if cache.exists():
        cached = pd.read_csv(cache)
        # Solo sirve si los cubos se tomaron en las mismas posiciones (otra corrección las mueve)
        same = (
            {"coordX", "coordY", "coordZ"} <= set(cached.columns)
            and len(cached) == len(detections)
            and np.allclose(cached[["coordX", "coordY", "coordZ"]].to_numpy(), xyz_all, atol=1e-3)
        )
        if same:
            return cached["resnet29"]
    config = json.loads((clf_run / "config.json").read_text(encoding="utf-8"))
    folds = classifier_folds(config)
    check_folds(folds, clf_run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for k in range(config["n_folds"]):
        model = build_model(config["model"]).to(device).eval()
        model.load_state_dict(torch.load(clf_run / f"fold{k}" / "best.pt", map_location=device))
        models.append(model)
    low, high = config["window"]
    size = config["size"]

    out = np.full(len(detections), np.nan)
    groups = detections.groupby("seriesuid").indices
    progress = make_progress()
    with progress:
        task = progress.add_task("ResNet29", total=len(groups), info="")
        for uid, rows in groups.items():
            volume = read_mhd(scan_path(root, uid))
            xyz = detections.iloc[rows][["coordX", "coordY", "coordZ"]].to_numpy()
            cubes = np.stack([volume.sample_cube(c, size, 1.0) for c in xyz])
            x = torch.from_numpy(cubes).to(device)[:, None]
            x = (x.clamp(low, high) - low) / (high - low)
            fold = folds.get(patient_key(uid))
            chosen = [models[fold]] if fold is not None else models
            prob = torch.stack([torch.sigmoid(m(x)[:, 0]) for m in chosen]).mean(0)
            out[rows] = prob.cpu().numpy()
            progress.update(task, advance=1, info=uid[-12:])
    table = pd.DataFrame(xyz_all, columns=["coordX", "coordY", "coordZ"]).round(3)
    table["resnet29"] = out
    table.to_csv(cache, index=False)
    return pd.Series(out)


def cache_name(clf_run: Path) -> str:
    """Los puntajes guardados dependen del clasificador: uno por cada uno."""
    return "resnet29.csv" if clf_run.name == DEFAULT_CLF else f"puntajes_{clf_run.name}.csv"


def suffix(clf_run: Path) -> str:
    return "_resnet29" if clf_run.name == DEFAULT_CLF else f"_{clf_run.name}"


def combine(detections: pd.DataFrame, p_resnet, w: float) -> pd.DataFrame:
    out = detections.copy()
    p_det = out["probability"].clip(1e-6, 1)
    p_cls = np.clip(np.asarray(p_resnet, dtype=float), 1e-6, 1)
    out["probability"] = np.round(p_det ** (1 - w) * p_cls**w, 6)
    return out


def cpm_luna(detections: pd.DataFrame, series, tmp: Path) -> dict:
    detections.to_csv(tmp, index=False)
    return evaluate_luna(series, tmp, with_nodules_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="Carpeta con LUNA/ y LNDB/")
    parser.add_argument("--run", type=Path, required=True, help="Corrida del detector a filtrar")
    parser.add_argument(
        "--calibracion", type=Path, default=Path("outputs/detector/monai_calibracion")
    )
    parser.add_argument(
        "--clasificador", type=Path, default=Path("outputs/runs/resnet29_patient_aug")
    )
    parser.add_argument("--peso", type=float, help="Usar este w en vez de elegirlo")
    parser.add_argument(
        "--correccion-fija",
        action="store_true",
        help="corregir la corrida de calibración con configs/correccion_monai.json en vez de "
        "ajustarla sobre ella misma (para elegir w en estudios que no se usaron al corregir)",
    )
    args = parser.parse_args()

    # 1. Elegir w en la calibración (LUNA16, subconjuntos 1 a 9)
    luna_nodules, _ = panel.load_annotations()
    calib = panel.load_detector_run(args.calibracion.name, args.calibracion.parent)
    if args.correccion_fija:
        correction = analysis.load_correction()
        calib_det = analysis.apply_correction(calib.detections, correction)
    else:
        calib_det = apply(calib.detections, fit(calib, luna_nodules))
    calib_det = calib_det.reset_index(drop=True)
    cache = cache_name(args.clasificador)
    calib_p = classify(calib_det, args.root, args.clasificador, args.calibracion / cache)
    tmp = args.calibracion / "_resnet29_tmp.csv"
    choice = {}
    for w in WEIGHTS:
        choice[w] = cpm_luna(combine(calib_det, calib_p, w), calib.done, tmp)["cpm"]
    tmp.unlink()
    w = args.peso if args.peso is not None else max(choice, key=choice.get)
    print("CPM en calibración según w:", choice, "-> w =", w)

    # 2. Aplicarlo a la corrida objetivo
    run = panel.load_detector_run(args.run.name, args.run.parent)
    det = run.detections.reset_index(drop=True)
    p = classify(det, args.root, args.clasificador, args.run / cache)
    out = args.run.with_name(args.run.name + suffix(args.clasificador))
    out.mkdir(parents=True, exist_ok=True)
    filtered = combine(det, p, w)
    filtered.to_csv(out / "detections.csv", index=False)
    for name in ("done.txt", "times.csv"):
        if (args.run / name).exists():
            shutil.copy(args.run / name, out / name)
    filtro = {
        "clasificador": args.clasificador.name,
        "peso": w,
        "elegido_en": args.calibracion.name,
        "correccion_fija": args.correccion_fija,
        "cpm_calibracion_por_peso": {str(k): v for k, v in choice.items()},
    }
    config = {**run.config, "filtro_resnet29": filtro, "filtrada_de": args.run.name}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if run.config.get("dataset") == "lndb":
        from evaluar_lndb import metrics_for

        csv_gt = args.root / "LNDB" / "trainset_csv" / "trainNodules_gt.csv"
        metrics = metrics_for(filtered, run.done, csv_gt)
        before = metrics_for(det, run.done, csv_gt)
    else:
        metrics = {
            "fold": run.config.get("fold"),
            "all_scans": evaluate_luna(run.done, out / "detections.csv", False),
            "scans_with_nodules": evaluate_luna(run.done, out / "detections.csv", True),
        }
        before = {"all_scans": cpm_luna(det, run.done, out / "_antes.csv")}
        (out / "_antes.csv").unlink()
    metrics["filtro_resnet29"] = filtro
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log_detector_run(out)

    for name, m in (("Antes", before), ("Con ResNet29", metrics)):
        a = m["all_scans"]
        print(f"{name}: CPM {a['cpm']} IC {a['cpm_ci95']}  FROC {a['froc']}")
        if "acuerdo_2" in m:
            print(f"   acuerdo >= 2: CPM {m['acuerdo_2']['cpm']} IC {m['acuerdo_2']['cpm_ci95']}")
    print(f"Guardado en {out}")


if __name__ == "__main__":
    main()
