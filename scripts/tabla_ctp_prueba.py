"""Tabla de correspondencia de prueba para CTP: PatientID de estudios públicos a DL-P0001.

Solo para la cadena de prueba con series públicas de LIDC-IDRI: se niega a leer cualquier otra
serie. Escribe el archivo que el anonimizador de CTP consulta con @lookup, una línea por
paciente (``ptid/<PatientID> = DL-P0001``); un paciente que no esté en la tabla queda en la
cuarentena de CTP y no sigue al nodo. No muestra ningún PatientID.

En el hospital esta tabla la arma el custodio con la lista de estudios seleccionados, la guarda
cifrada y nunca sale de la estación de anonimización (ver el protocolo de anonimización).

Uso (PowerShell, en la carpeta del proyecto, con el .venv):
    # Tabla para dos series; queda en outputs\\cadena_ctp\\tabla (fuera de git)
    .venv\\Scripts\\python scripts\\tabla_ctp_prueba.py data\\lidc_idri\\<serie> `
        data\\lidc_idri\\<otra>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLE = ROOT / "outputs/cadena_ctp/tabla/tabla_correspondencia.properties"
KEY_TYPE = "ptid"  # el mismo de @lookup(this,ptid) en docker/ctp/deeplung-anonimizador.script


def patient_id(folder: Path) -> str:
    """PatientID de una serie pública; se niega si la serie no es de un conjunto público."""
    from pydicom import dcmread

    from deeplung.data.privacy import public_dicom_source

    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        try:
            ds = dcmread(path, stop_before_pixels=True)
        except Exception:
            continue
        if not public_dicom_source(str(ds.get("SeriesInstanceUID", ""))):
            raise SystemExit(
                f"{folder.name}: no es una serie pública; esta tabla es solo de prueba"
            )
        value = str(ds.get("PatientID", "") or "").strip()
        if not value:
            raise SystemExit(f"{folder.name}: la serie no tiene PatientID")
        return value
    raise SystemExit(f"{folder}: sin archivos DICOM")


def build_table(folders: list[Path]) -> dict[str, str]:
    """PatientID a código, en el orden en que aparecen; un paciente con dos series, un código."""
    codes: dict[str, str] = {}
    for folder in folders:
        pid = patient_id(folder)
        codes.setdefault(pid, f"DL-P{len(codes) + 1:04d}")
    return codes


def write_table(codes: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{KEY_TYPE}/{pid} = {code}" for pid, code in codes.items()]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("carpetas", nargs="+", type=Path, help="series públicas de LIDC-IDRI")
    parser.add_argument("--salida", type=Path, default=DEFAULT_TABLE, help="archivo de la tabla")
    args = parser.parse_args(argv)
    codes = build_table(args.carpetas)
    write_table(codes, args.salida)
    print(f"Tabla con {len(codes)} pacientes en {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
