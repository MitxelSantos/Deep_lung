"""Corre el RetinaNet preentrenado de MONAI en un fold de LUNA16 y calcula FROC y CPM.

Guarda las detecciones de cada estudio apenas termina, así que si se interrumpe se puede
volver a lanzar y sigue donde quedó. Al final escribe metrics.json.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\evaluar_detector.py --root D:\\...\\Deep_Lung --fold 0
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from deeplung.evaluate import CPM_FP_RATES, cpm_interval, froc, match_scan
from deeplung.progress import keep_awake, make_progress, peak_ram_gb
from deeplung.tracking import log_detector_run

EXTERNAL = Path("data/external")
EVAL_DIR = EXTERNAL / "luna16/evaluation/evaluationScript/annotations"
FIELDS = ["seriesuid", "coordX", "coordY", "coordZ", "sizeX", "sizeY", "sizeZ", "probability"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_series(rows, diameter_key="diameter_mm"):
    out = defaultdict(lambda: ([], []))
    for r in rows:
        out[r["seriesuid"]][0].append([float(r[k]) for k in ("coordX", "coordY", "coordZ")])
        out[r["seriesuid"]][1].append(float(r[diameter_key]))
    return out


def finished_series(out_csv: Path) -> set[str]:
    """Estudios terminados, según done.txt, y limpieza de los que quedaron a medias.

    Un estudio se anota en done.txt después de escribir todas sus detecciones. Si el proceso se
    cortó en medio, el CSV puede tener parte de sus filas (o una última línea cortada): esas
    filas se quitan para que el estudio se repita completo.
    """
    done_file = out_csv.with_name("done.txt")
    if not done_file.exists():
        # Corridas antiguas sin done.txt: cuenta lo que haya en el CSV
        return {r["seriesuid"] for r in read_csv(out_csv)} if out_csv.exists() else set()
    done = set(done_file.read_text().split())
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        keep = [r for r in rows[1:] if len(r) == len(FIELDS) and r[0] in done]
        if len(keep) != len(rows) - 1:
            tmp = out_csv.with_suffix(".tmp")
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                writer.writerows(keep)
            tmp.replace(out_csv)
            print(f"Se quitaron {len(rows) - 1 - len(keep)} filas de estudios sin terminar")
    return done


def mhd_reader(folder: Path):
    """Lee cada estudio como <folder>/<seriesuid>.mhd (LUNA16 y LNDb)."""
    from deeplung.data.volume import read_mhd

    return lambda uid: read_mhd(folder / f"{uid}.mhd")


def dicom_reader(folder: Path):
    """Lee cada estudio de la carpeta DICOM <folder>/<seriesuid>/ (LIDC-IDRI, de TCIA)."""
    from deeplung.data.dicom import read_folder

    return lambda uid: read_folder(folder / uid, uid)


def run_detector(series, root, weights, out_csv, roi, backbone="resnet50", reader=None):
    """Corre el detector en cada estudio pendiente; reader(uid) da su volumen (mhd por defecto)."""
    import torch

    from deeplung.detect import detect, load_pretrained

    reader = reader or mhd_reader(root)

    done = finished_series(out_csv)
    done_file = out_csv.with_name("done.txt")
    pending = [s for s in series if s not in done]
    if not pending:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    detector = load_pretrained(weights, device, roi, backbone)
    new = not out_csv.exists()
    times = out_csv.with_name("times.csv")
    with (
        open(out_csv, "a", newline="", encoding="utf-8") as f,
        open(done_file, "a") as log,
        open(times, "a", encoding="utf-8") as tlog,
        make_progress() as progress,
    ):
        writer = csv.writer(f)
        if new:
            writer.writerow(FIELDS)
        task = progress.add_task(
            "estudios", total=len(series), completed=len(series) - len(pending), info=""
        )
        for uid in pending:
            start = time.perf_counter()
            centers, sizes, scores = detect(detector, reader(uid), device)
            for c, s, p in zip(centers, sizes, scores, strict=True):
                writer.writerow([uid, *np.round(c, 3), *np.round(s, 2), f"{p:.6f}"])
            f.flush()
            log.write(uid + "\n")
            log.flush()
            secs = time.perf_counter() - start
            tlog.write(f"{uid},{secs:.1f}\n")
            tlog.flush()
            strong = int((scores > 0.5).sum())
            ram = peak_ram_gb()
            progress.update(
                task,
                advance=1,
                info=f"último: {len(scores)} detecciones, {strong} > 0,5, {secs:.0f} s, "
                f"pico RAM {ram or 0:.1f} GB",
            )


def evaluate(series, out_csv, with_nodules_only):
    nodules = by_series(read_csv(EVAL_DIR / "annotations.csv"))
    ignored = by_series(read_csv(EVAL_DIR / "annotations_excluded.csv"))
    detections = defaultdict(lambda: ([], []))
    for r in read_csv(out_csv):
        detections[r["seriesuid"]][0].append([float(r[k]) for k in ("coordX", "coordY", "coordZ")])
        detections[r["seriesuid"]][1].append(float(r["probability"]))
    if with_nodules_only:
        series = [s for s in series if s in nodules]
    scans = [match_scan(*detections[s], *nodules[s], *ignored[s]) for s in series]
    sens = froc(scans)
    # En LUNA16 cada serie cuenta como un paciente
    low, high = cpm_interval({sid: [scan] for sid, scan in zip(series, scans, strict=True)})
    return {
        "scans": len(scans),
        "nodules": int(sum(s.n_nodules for s in scans)),
        "detected_any_score": int(sum(len(s.tp_scores) for s in scans)),
        "froc": {str(r): round(float(v), 4) for r, v in zip(CPM_FP_RATES, sens, strict=True)},
        "cpm": round(float(sens.mean()), 4),
        "cpm_ci95": [round(low, 4), round(high, 4)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="carpeta con LUNA/ y LNDB/")
    parser.add_argument(
        "--fold",
        type=int,
        nargs="+",
        default=[0],
        help="subconjuntos de LUNA16; el modelo publicado solo vale como prueba en el 0",
    )
    parser.add_argument("--weights", type=Path, default=EXTERNAL / "monai_retinanet/model.pt")
    parser.add_argument("--folds", type=Path, default=EXTERNAL / "luna16/official_folds.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs/detector/monai_fold0"))
    parser.add_argument("--roi", type=int, nargs=3, default=[192, 192, 80])
    parser.add_argument(
        "--red", default="resnet50", help="red base de los pesos (resnet50 en el bundle)"
    )
    parser.add_argument("--solo-evaluar", action="store_true")
    parser.add_argument(
        "--dicom",
        type=Path,
        help="leer cada estudio del DICOM original en <carpeta>/<seriesuid>/ en vez del .mhd "
        "(las series de LIDC-IDRI que baja scripts/descargar_lidc.py)",
    )
    parser.add_argument(
        "--series",
        type=Path,
        help="archivo con un seriesuid por línea, para correr solo esos estudios del fold "
        "(sirve para experimentos; el FROC de un subconjunto no es comparable con el del fold)",
    )
    args = parser.parse_args()

    series = sorted(r["patient_id"] for r in read_csv(args.folds) if int(r["fold"]) in args.fold)
    if args.series:
        wanted = set(args.series.read_text(encoding="utf-8").split())
        if missing := wanted - set(series):
            raise SystemExit(
                f"{len(missing)} estudios de --series no están en los folds {args.fold}"
            )
        series = [s for s in series if s in wanted]
    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / "detections.csv"
    # Lo lee el panel para mostrar el avance y abrir las imágenes
    run_info = {
        "fold": args.fold[0] if len(args.fold) == 1 else args.fold,
        "roi": args.roi,
        "series": len(series),
        "subset": str(args.series) if args.series else None,
        "root": str(args.root.resolve()),
        "weights": str(args.weights),
        "red": args.red,
        "dicom": str(args.dicom.resolve()) if args.dicom else None,
    }
    (args.out / "config.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    if not args.solo_evaluar:
        with keep_awake():  # que Windows no se suspenda en corridas largas
            reader = dicom_reader(args.dicom) if args.dicom else None
            run_detector(
                series, args.root / "LUNA/Data", args.weights, out_csv, args.roi, args.red, reader
            )
    metrics = {
        "fold": args.fold[0] if len(args.fold) == 1 else args.fold,
        "roi": args.roi,
        "all_scans": evaluate(series, out_csv, with_nodules_only=False),
        "scans_with_nodules": evaluate(series, out_csv, with_nodules_only=True),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log_detector_run(args.out)  # en MLflow, si está instalado
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
