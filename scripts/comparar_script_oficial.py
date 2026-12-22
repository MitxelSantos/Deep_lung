"""Compara el FROC de deeplung con el script oficial de LUNA16 sobre las mismas detecciones.

El script oficial (noduleCADEvaluationLUNA16.py) está en Python 2. Este programa copia el
script a la carpeta de la corrida con los cambios mínimos para Python 3 (print, iteritems,
lectura de CSV y dos argumentos de matplotlib), lo ejecuta sin bootstrap y compara sus siete
sensibilidades y su CPM con los de ``deeplung.evaluate``. El script oficial no se copia al
repositorio: queda en ``outputs/``, que no se versiona.

El script oficial necesita scikit-learn y matplotlib. Para no tocar el entorno del proyecto
(torch y MONAI dependen de su numpy), se puede usar otro intérprete con ``--python``.

Uso (PowerShell, en la carpeta del proyecto):
    # Entorno aparte solo para el script oficial
    python -m venv $env:TEMP\\venv_oficial
    & $env:TEMP\\venv_oficial\\Scripts\\python -m pip install scikit-learn matplotlib
    # Comparar la corrida del subconjunto 0
    python scripts\\comparar_script_oficial.py outputs\\detector\\monai_fold0 `
        --python $env:TEMP\\venv_oficial\\Scripts\\python.exe
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from deeplung import panel
from deeplung.evaluate import CPM_FP_RATES, froc, match_scan

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "data/external/luna16/evaluation/evaluationScript"
LABELS = ["1/8", "1/4", "1/2", "1", "2", "4", "8"]


def port_to_python3(source: Path, target: Path) -> None:
    """Copia el script oficial con los cambios mínimos para Python 3, sin tocar su lógica."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("exampleFiles", "*.pyc"))
    main = target / "noduleCADEvaluationLUNA16.py"
    code = main.read_text(encoding="utf-8")
    code = re.sub(r"^(\s*)print (.+)$", r"\1print(\2)", code, flags=re.MULTILINE)
    code = code.replace(".iteritems()", ".items()")
    code = code.replace("basex=2", "base=2").replace("plt.grid(b=True", "plt.grid(visible=True")
    # Solo se comparan los puntos de la curva; el bootstrap del script es por punto, no del CPM
    code = code.replace("bPerformBootstrapping = True", "bPerformBootstrapping = False")
    main.write_text(code, encoding="utf-8")
    tools = target / "tools/csvTools.py"
    tools.write_text(
        tools.read_text(encoding="utf-8")
        .replace('open(filename, "rb")', 'open(filename, "r", newline="")')
        .replace('open(filename, "wb")', 'open(filename, "w", newline="")'),
        encoding="utf-8",
    )


def run_official(run_dir: Path, series: list[str], python: str) -> dict:
    work = run_dir / "oficial"
    script = work / "script"
    port_to_python3(OFFICIAL, script)
    (work / "seriesuids.csv").write_text("\n".join(series) + "\n", encoding="utf-8")
    shutil.copy(run_dir / "detections.csv", work / "deeplung.csv")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    annotations = OFFICIAL / "annotations"
    subprocess.run(
        [
            python,
            "noduleCADEvaluationLUNA16.py",
            str(annotations / "annotations.csv"),
            str(annotations / "annotations_excluded.csv"),
            str((work / "seriesuids.csv").resolve()),
            str((work / "deeplung.csv").resolve()),
            str(work.resolve()),
        ],
        cwd=script,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,  # imprime una línea por estudio
    )
    curve = np.loadtxt(work / "froc_deeplung.txt", delimiter=",", ndmin=2)
    # El script grafica np.interp sobre su curva; se lee en las mismas siete tasas
    sens = np.interp(CPM_FP_RATES, curve[:, 0], curve[:, 1])
    counts = {}
    for line in (work / "CADAnalysis.txt").read_text(encoding="utf-8").splitlines():
        if ":" in line and line.strip()[0].isalpha():
            key, _, value = line.strip().partition(":")
            counts[key] = value.strip()
    return {"sensitivity": sens, "counts": counts, "folder": work}


def run_ours(run_dir: Path, series: list[str]) -> np.ndarray:
    det = pd.read_csv(run_dir / "detections.csv")
    groups = dict(tuple(det.groupby("seriesuid")))
    nodules, ignored = panel.load_annotations()
    scans = []
    for uid in series:
        d = groups.get(uid)
        xyz = d[["coordX", "coordY", "coordZ"]].to_numpy() if d is not None else np.empty((0, 3))
        scores = d["probability"].to_numpy() if d is not None else np.empty(0)
        scans.append(
            match_scan(xyz, scores, *nodules.get(uid, ([], [])), *ignored.get(uid, ([], [])))
        )
    return froc(scans)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="Carpeta de la corrida, con detections.csv")
    parser.add_argument("--python", default=sys.executable, help="Python con sklearn y matplotlib")
    parser.add_argument("--tol", type=float, default=1e-6, help="Diferencia máxima aceptada")
    args = parser.parse_args()

    series = (args.run / "done.txt").read_text().split()
    official = run_official(args.run, series, args.python)
    ours = run_ours(args.run, series)
    diff = np.abs(official["sensitivity"] - ours)

    table = pd.DataFrame(
        {
            "falsos por estudio": LABELS,
            "script oficial": official["sensitivity"].round(4),
            "deeplung": ours.round(4),
            "diferencia": diff,
        }
    )
    print(f"{len(series)} estudios de {args.run.name}\n")
    print(table.to_string(index=False))
    cpm_official, cpm_ours = official["sensitivity"].mean(), ours.mean()
    print(f"\nCPM: script oficial {cpm_official:.4f}, deeplung {cpm_ours:.4f}")
    for key in ("True positives", "False positives", "False negatives", "Total number of nodules"):
        print(f"  {key} (oficial): {official['counts'].get(key)}")

    result = {
        "series": len(series),
        "official": dict(zip(LABELS, official["sensitivity"].tolist(), strict=True)),
        "deeplung": dict(zip(LABELS, ours.tolist(), strict=True)),
        "cpm_official": cpm_official,
        "cpm_deeplung": cpm_ours,
        "max_difference": float(diff.max()),
        "counts_official": official["counts"],
    }
    out = official["folder"] / "comparacion.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nGuardado en {out}")
    if diff.max() > args.tol:
        sys.exit(f"Las sensibilidades difieren en hasta {diff.max():.2e}")
    print(f"Coinciden: diferencia máxima {diff.max():.1e}")


if __name__ == "__main__":
    main()
