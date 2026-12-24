"""Lectura de una serie de TC en DICOM (un archivo por corte) como ``Volume``.

DICOM ya usa coordenadas LPS en mm, las mismas de LUNA16 y LNDb, así que las detecciones
quedan en el mismo sistema que con un .mhd. Nunca se devuelven ni se muestran los valores de
los campos del paciente: solo sus nombres, para avisar si el estudio no está anonimizado.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deeplung.data.privacy import remaining_identifiers
from deeplung.data.volume import Volume


@dataclass(frozen=True)
class Series:
    uid: str
    description: str
    slices: int
    files: tuple  # rutas u objetos con read(): lo que acepta pydicom.dcmread
    identifiers: tuple[str, ...]  # campos de riesgo con valor (nombres, no valores)


def _read(source, header_only: bool):
    import pydicom

    if hasattr(source, "seek"):
        source.seek(0)
    return pydicom.dcmread(source, stop_before_pixels=header_only, force=False)


def check_decoder(ds) -> None:
    """Falla con un mensaje claro si los cortes vienen comprimidos y falta su decodificador.

    pydicom lee RLE y, con Pillow, JPEG 2000. JPEG sin pérdida (Process 14) y JPEG-LS, los más
    comunes en un PACS, necesitan python-gdcm (en el extra «panel» y en las versiones fijas).
    """
    from pydicom.pixels import get_decoder

    syntax = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
    if syntax is None or not syntax.is_compressed:
        return
    try:
        available = get_decoder(syntax).is_available
    except NotImplementedError:  # sintaxis que pydicom no sabe decodificar
        available = False
    if not available:
        raise ValueError(
            f"Los cortes vienen comprimidos en «{syntax.name}» y no hay un decodificador "
            "instalado para ese formato. Instala python-gdcm con la versión de "
            "requirements/constraints.txt."
        )


def find_series(sources) -> list[Series]:
    """Agrupa los archivos por serie y devuelve las de TC, de más a menos cortes.

    ``sources`` son rutas o archivos abiertos. Los que no son DICOM se saltan.
    """
    from pydicom.errors import InvalidDicomError

    groups, headers = defaultdict(list), {}
    for source in sources:
        try:
            ds = _read(source, header_only=True)
        except (InvalidDicomError, OSError, ValueError):
            continue
        if getattr(ds, "Modality", "CT") != "CT" or "ImagePositionPatient" not in ds:
            continue
        uid = str(ds.get("SeriesInstanceUID", "sin UID"))
        groups[uid].append(source)
        headers.setdefault(uid, ds)
    series = [
        Series(
            uid,
            str(headers[uid].get("SeriesDescription", "") or "sin descripción"),
            len(files),
            tuple(files),
            tuple(remaining_identifiers(headers[uid])),
        )
        for uid, files in groups.items()
    ]
    return sorted(series, key=lambda s: -s.slices)


def files_in(folder: str | Path) -> list[Path]:
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"No existe la carpeta {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file())


def read_folder(folder: str | Path, uid: str | None = None, min_slices: int = 16) -> Volume:
    """Lee una serie de TC de una carpeta: la del UID pedido o, sin UID, la de más cortes."""
    series = find_series(files_in(folder))
    if uid is not None:
        series = [s for s in series if s.uid == uid]
    if not series:
        wanted = " con ese SeriesInstanceUID" if uid else ""
        raise ValueError(f"No hay una serie de TC{wanted} en {folder}")
    return read_series(series[0], min_slices)


def read_series(series: Series, min_slices: int = 16) -> Volume:
    """Volumen en HU con los cortes ordenados a lo largo de la normal del plano."""
    if series.slices < min_slices:
        raise ValueError(
            f"La serie tiene {series.slices} cortes; se necesitan al menos {min_slices}"
        )
    slices = [_read(f, header_only=False) for f in series.files]
    orientation = np.array(slices[0].ImageOrientationPatient, dtype=float)
    row, col = orientation[:3], orientation[3:]
    normal = np.cross(row, col)
    for ds in slices:
        if not np.allclose(
            np.array(ds.ImageOrientationPatient, dtype=float), orientation, atol=1e-4
        ):
            raise ValueError("Los cortes no tienen todos la misma orientación")
    positions = np.array([ds.ImagePositionPatient for ds in slices], dtype=float)
    order = np.argsort(positions @ normal)
    slices = [slices[i] for i in order]
    positions = positions[order]

    lateral = positions - np.outer(positions @ normal, normal)
    if np.abs(lateral - lateral[0]).max() > 0.5:
        raise ValueError("Los cortes no se apilan sobre la normal (¿gantry inclinado?)")
    gaps = np.diff(positions @ normal)
    if np.any(gaps <= 1e-3):
        raise ValueError("Hay cortes repetidos en la misma posición (¿dos series mezcladas?)")
    step = float(np.median(gaps))
    if np.any(np.abs(gaps - step) > 0.1 * step):
        raise ValueError(
            "El espacio entre cortes no es uniforme: faltan cortes o hay varias series"
        )

    check_decoder(slices[0])
    shape = (int(slices[0].Rows), int(slices[0].Columns))
    array = np.empty((len(slices), *shape), dtype=np.int16)
    for k, ds in enumerate(slices):
        if (int(ds.Rows), int(ds.Columns)) != shape:
            raise ValueError("Los cortes no tienen todos el mismo tamaño")
        try:
            pixels = ds.pixel_array.astype(np.float32)
        except Exception as error:  # compresión sin decodificador instalado, entre otros
            raise ValueError(f"No se pudo leer la imagen del corte {k + 1}: {error}") from error
        hu = pixels * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
        array[k] = np.rint(hu).clip(-32768, 32767).astype(np.int16)

    row_mm, col_mm = (float(v) for v in slices[0].PixelSpacing)  # filas, columnas
    # Ejes del Volume: x avanza por columnas (dirección de la fila), y por filas, z por cortes
    direction = np.column_stack([row, col, normal])
    spacing = np.array([col_mm, row_mm, step])
    return Volume(array, positions[0], spacing, direction)
