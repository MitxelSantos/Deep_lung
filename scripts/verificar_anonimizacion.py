"""Verifica una carpeta de DICOM ya anonimizados, sin mostrar ningún valor.

Lo corre el custodio dentro del hospital, después de anonimizar con la herramienta del
protocolo y antes de entregar los estudios. Es una segunda revisión, independiente de esa
herramienta. Por cada serie cuenta, en nombres de campos y número de archivos:

- campos de identidad con valor, campos privados y la marca de texto sobre la imagen;
- UID sin regenerar: los que no empiezan con una raíz permitida (la del anonimizador);
- imágenes que no son de una serie axial original de TC (localizadores, capturas, derivadas);
- avisos para revisar a mano: texto libre y falta de PatientIdentityRemoved=YES.

Una serie con cualquiera de los tres primeros puntos queda rechazada. El informe no muestra
UID ni rutas (pueden llevar nombres), salvo con --mostrar-rutas. No sustituye la revisión
visual del texto escrito sobre la imagen. Sale con código 1 si alguna serie queda rechazada.

Uso (PowerShell, en el equipo del hospital):
    # La raíz es la que el anonimizador usa para los UID nuevos
    .venv\\Scripts\\python scripts\\verificar_anonimizacion.py D:\\anonimizados `
        --raiz 1.2.826.0.1.3680043.8.498 --informe D:\\actas\\verificacion.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from deeplung.data.privacy import audit_dataset
from deeplung.progress import make_progress

REJECTING = ("identidad", "uid", "serie")
TITLES = {
    "identidad": "campos de identidad con valor",
    "uid": "UID sin regenerar",
    "serie": "no son de una serie axial original",
    "avisos": "para revisar a mano",
}


def audit_folder(folder: Path, roots: list[str]) -> dict:
    """Revisa cada archivo de la carpeta y agrupa por serie. Sin valores ni UID en el resultado."""
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError

    files = sorted(p for p in folder.rglob("*") if p.is_file())
    series = defaultdict(lambda: {"archivos": 0, "carpeta": None} | {k: Counter() for k in TITLES})
    not_dicom = 0
    with make_progress() as progress:
        task = progress.add_task("archivos", total=len(files), info="")
        for path in files:
            progress.update(task, advance=1)
            try:
                ds = dcmread(path, stop_before_pixels=True)
            except (InvalidDicomError, OSError, ValueError):
                not_dicom += 1
                continue
            entry = series[str(ds.get("SeriesInstanceUID", "sin SeriesInstanceUID"))]
            entry["archivos"] += 1
            entry["carpeta"] = entry["carpeta"] or str(path.parent.relative_to(folder))
            for category, names in audit_dataset(ds, roots).items():
                entry[category].update(names)

    report = []
    for number, entry in enumerate(series.values(), start=1):
        row = {"numero": number, "archivos": entry["archivos"], "carpeta": entry["carpeta"]}
        row |= {k: dict(sorted(entry[k].items())) for k in TITLES}
        row["aprobada"] = not any(row[k] for k in REJECTING)
        report.append(row)
    return {
        "archivos_dicom": sum(r["archivos"] for r in report),
        "archivos_no_dicom": not_dicom,
        "series": report,
        "aprobadas": sum(r["aprobada"] for r in report),
    }


def print_report(result: dict, show_paths: bool) -> None:
    print(
        f"\n{len(result['series'])} series, {result['archivos_dicom']} archivos DICOM, "
        f"{result['archivos_no_dicom']} que no son DICOM"
    )
    for row in result["series"]:
        where = f", {row['carpeta']}" if show_paths else ""
        verdict = "APROBADA" if row["aprobada"] else "RECHAZADA"
        print(f"Serie {row['numero']} ({row['archivos']} archivos{where}): {verdict}")
        for category, title in TITLES.items():
            if row[category]:
                detail = ", ".join(f"{name} ({n})" for name, n in row[category].items())
                print(f"  - {title}: {detail}")
    print(f"Resultado: {result['aprobadas']} de {len(result['series'])} series aprobadas")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("carpeta", type=Path, help="carpeta con los DICOM anonimizados")
    parser.add_argument(
        "--raiz",
        nargs="+",
        required=True,
        help="raíces permitidas para los UID nuevos, por ejemplo la del anonimizador",
    )
    parser.add_argument("--informe", type=Path, help="guarda el informe en JSON (sin valores)")
    parser.add_argument(
        "--mostrar-rutas",
        action="store_true",
        help="muestra la carpeta de cada serie (solo para el custodio: puede llevar nombres)",
    )
    args = parser.parse_args()
    if not args.carpeta.is_dir():
        parser.error(f"no existe la carpeta {args.carpeta}")

    result = audit_folder(args.carpeta, args.raiz)
    if not args.mostrar_rutas:
        for row in result["series"]:
            row.pop("carpeta")
    print_report(result, args.mostrar_rutas)
    if args.informe:
        args.informe.parent.mkdir(parents=True, exist_ok=True)
        args.informe.write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    approved = result["series"] and result["aprobadas"] == len(result["series"])
    sys.exit(0 if approved else 1)


if __name__ == "__main__":
    main()
