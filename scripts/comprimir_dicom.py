"""Prueba el lector DICOM con estudios comprimidos sin pérdida, como los que guarda un PACS.

Toma series sin comprimir descargadas con scripts/descargar_lidc.py, las copia a cuatro
formatos comprimidos sin pérdida (RLE, JPEG sin pérdida Process 14, JPEG-LS y JPEG 2000) con
GDCM y lee cada copia con el lector del proyecto. Cuenta como idéntica si da las mismas HU,
vóxel por vóxel, el mismo origen, el mismo espaciado y la misma orientación que la original.

Si pylibjpeg está instalado (no es dependencia del proyecto), además verifica cada corte con
ese decodificador, independiente de GDCM. Escribe <salida>/comprimidos.csv.

Uso (PowerShell, en la carpeta del proyecto):
    # Tres series de data\\lidc_idri, copias en data\\lidc_comprimido
    .venv\\Scripts\\python scripts\\comprimir_dicom.py --series <uid1> <uid2> <uid3>
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from deeplung.data import dicom

FORMATS = {  # carpeta: nombre de la sintaxis en GDCM
    "rle": "RLELossless",
    "jpeg_sin_perdida": "JPEGLosslessProcess14_1",
    "jpeg_ls": "JPEGLSLossless",
    "jpeg2000": "JPEG2000Lossless",
}
FIELDS = ["seriesuid", "formato", "sintaxis", "cortes", "tamano_relativo", "identico", "error"]


def transcode(src: Path, dst: Path, syntax: str) -> None:
    """Copia un corte DICOM a otra sintaxis de transferencia con GDCM."""
    import gdcm

    reader = gdcm.ImageReader()
    reader.SetFileName(str(src))
    if not reader.Read():
        raise ValueError(f"GDCM no pudo leer {src.name}")
    change = gdcm.ImageChangeTransferSyntax()
    change.SetTransferSyntax(gdcm.TransferSyntax(getattr(gdcm.TransferSyntax, syntax)))
    change.SetInput(reader.GetImage())
    if not change.Change():
        raise ValueError(f"GDCM no pudo comprimir {src.name}")
    writer = gdcm.ImageWriter()
    writer.SetFileName(str(dst))
    writer.SetFile(reader.GetFile())
    writer.SetImage(change.GetOutput())
    if not writer.Write():
        raise ValueError(f"GDCM no pudo escribir {dst.name}")


def same_volume(a, b) -> bool:
    return (
        np.array_equal(a.array, b.array)
        and np.array_equal(a.origin, b.origin)
        and np.allclose(a.spacing, b.spacing, atol=1e-6)
        and np.array_equal(a.direction, b.direction)
    )


def independent_check(files: list[Path], folder: Path) -> int | None:
    """Cortes que pylibjpeg decodifica distinto del original, o None si no está instalado."""
    try:
        import pylibjpeg  # noqa: F401
    except ImportError:
        return None
    from pydicom import dcmread
    from pydicom.pixels import pixel_array

    bad = 0
    for f in files:
        copy = folder / f.name
        syntax = dcmread(copy, stop_before_pixels=True).file_meta.TransferSyntaxUID
        plugin = "pydicom" if syntax.name == "RLE Lossless" else "pylibjpeg"
        bad += not np.array_equal(pixel_array(copy, decoding_plugin=plugin), dcmread(f).pixel_array)
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--series", nargs="+", required=True, help="SeriesInstanceUID")
    parser.add_argument("--dicom", type=Path, default=Path("data/lidc_idri"))
    parser.add_argument("--destino", type=Path, default=Path("data/lidc_comprimido"))
    parser.add_argument("--salida", type=Path, default=Path("outputs/dicom"))
    parser.add_argument("--formatos", nargs="+", choices=list(FORMATS), default=list(FORMATS))
    args = parser.parse_args()

    rows = []
    for uid in args.series:
        files = sorted(p for p in (args.dicom / uid).iterdir() if p.suffix == ".dcm")
        reference = dicom.read_folder(args.dicom / uid, uid)
        size = sum(f.stat().st_size for f in files)
        for name in args.formatos:
            folder = args.destino / name / uid
            folder.mkdir(parents=True, exist_ok=True)
            row = {"seriesuid": uid, "formato": name, "sintaxis": FORMATS[name], "error": ""}
            start = time.time()
            try:
                for f in files:
                    transcode(f, folder / f.name, FORMATS[name])
                row["cortes"] = len(files)
                row["tamano_relativo"] = round(
                    sum((folder / f.name).stat().st_size for f in files) / size, 3
                )
                row["identico"] = same_volume(dicom.read_folder(folder, uid), reference)
                bad = independent_check(files, folder)
                if bad:
                    row["error"] = f"{bad} cortes distintos según pylibjpeg"
            except (OSError, ValueError, ImportError) as error:
                row["error"] = str(error)
            rows.append(row)
            verdict = "idéntico" if row.get("identico") and not row["error"] else "FALLA"
            print(f"{uid[-12:]} {name:17s} {verdict} en {time.time() - start:.0f} s", flush=True)

    args.salida.mkdir(parents=True, exist_ok=True)
    with open(args.salida / "comprimidos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    ok = sum(bool(r.get("identico")) and not r["error"] for r in rows)
    print(f"{ok} de {len(rows)} copias comprimidas dan el mismo volumen que la original")


if __name__ == "__main__":
    main()
