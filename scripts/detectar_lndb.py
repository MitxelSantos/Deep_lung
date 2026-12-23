"""Corre el detector de MONAI en los estudios de LNDb (otro hospital, nunca vistos al entrenar).

El modelo publicado se entrenó con LUNA16, así que todo LNDb sirve como prueba externa: mide
si el detector generaliza a otro hospital y otros tomógrafos. Aquí solo se detecta; la
evaluación con las anotaciones de LNDb va aparte. Se puede interrumpir y retomar, y le pide a
Windows no suspender el equipo mientras trabaja.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\detectar_lndb.py --root "D:\\ruta\\a\\los\\datos"
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluar_detector import EXTERNAL, run_detector  # noqa: E402

from deeplung.progress import keep_awake  # noqa: E402
from deeplung.tracking import log_detector_run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="carpeta con LNDB/")
    parser.add_argument("--weights", type=Path, default=EXTERNAL / "monai_retinanet/model.pt")
    parser.add_argument("--out", type=Path, default=Path("outputs/detector/monai_lndb"))
    parser.add_argument("--roi", type=int, nargs=3, default=[192, 192, 80])
    parser.add_argument(
        "--red", default="resnet50", help="red base de los pesos (resnet50 en el bundle)"
    )
    args = parser.parse_args()

    data = args.root / "LNDB/Data"
    series = sorted(p.stem for p in data.glob("LNDb-*.mhd"))
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": "lndb",
        "roi": args.roi,
        "series": len(series),
        "root": str(args.root.resolve()),
        "weights": str(args.weights),
        "red": args.red,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    with keep_awake():
        run_detector(series, data, args.weights, args.out / "detections.csv", args.roi, args.red)
    log_detector_run(args.out)


if __name__ == "__main__":
    main()
