"""Análisis de un estudio nuevo con el detector, para la página «Analizar estudio» del panel.

Es software de investigación: no es un dispositivo médico. El estudio se lee en este equipo y
no se guarda: lo que se sube se copia a memoria y su carpeta temporal se borra enseguida.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from deeplung.data.privacy import hospital_site, public_dicom_source
from deeplung.data.volume import Volume, read_mhd, read_mhd_header

# Relativas a la carpeta del proyecto, no a la carpeta desde donde se corre
ROOT = Path(__file__).resolve().parents[2]
CORRECTION = ROOT / "configs/correccion_monai.json"
WEIGHTS = ROOT / "data/external/monai_retinanet/model.pt"
LPS_TO_RAS = np.array([-1.0, -1.0, 1.0])
COLUMNS = ["coordX", "coordY", "coordZ", "sizeX", "sizeY", "sizeZ", "probability"]
COLOR = "#38bdf8"


def load_correction(path: Path | None = None) -> dict | None:
    path = CORRECTION if path is None else path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def apply_correction(detections: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Resta el sesgo de posición (RAS) a centros en LPS, según el tamaño de cada caja."""
    out = detections.copy()
    for i, axis in enumerate("xyz"):
        size = out[f"size{axis.upper()}"]
        shift_ras = model[axis]["pendiente"] * size + model[axis]["constante"]
        out[f"coord{axis.upper()}"] = (
            out[f"coord{axis.upper()}"] - shift_ras * LPS_TO_RAS[i]
        ).round(3)
    return out


def upload_digest(files) -> str:
    """Identifica una subida. Nombre y tamaño no bastan: dos exportaciones del mismo tomógrafo
    pueden repetirlos. Se suma el identificador de la subida y el inicio de cada archivo (la
    cabecera DICOM, con sus UID), sin recorrer cientos de MB en cada recarga de la página."""
    digest = hashlib.sha256()
    for f in sorted(files, key=lambda f: f.name):
        digest.update(f"{f.name}:{f.size}:{getattr(f, 'file_id', '')}".encode())
        digest.update(f.getbuffer()[:65536])
    return digest.hexdigest()


def volume_from_uploads(files) -> Volume:
    """Volumen en memoria a partir de un .mhd y su .raw subidos.

    ``files`` son objetos con ``name`` y ``getvalue()`` (los de ``st.file_uploader``). Los
    archivos pasan por una carpeta temporal que se borra antes de volver.
    """
    by_name = {Path(f.name).name: f for f in files}
    headers = [n for n in by_name if n.lower().endswith(".mhd")]
    if len(headers) != 1:
        raise ValueError("Sube exactamente un archivo .mhd junto con su .raw")
    folder = Path(tempfile.mkdtemp(prefix="deeplung_"))
    try:
        mhd = folder / headers[0]
        mhd.write_bytes(by_name[headers[0]].getvalue())
        data_file = read_mhd_header(mhd).get("ElementDataFile", "")
        # Solo un nombre de archivo, nunca una ruta: el .mhd no decide qué se lee del disco
        if not data_file or Path(data_file).name != data_file or data_file not in by_name:
            raise ValueError(f"El .mhd pide «{data_file}»: súbelo junto con el .mhd")
        (folder / data_file).write_bytes(by_name[data_file].getvalue())
        volume = read_mhd(mhd)
        return Volume(np.array(volume.array), volume.origin, volume.spacing, volume.direction)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def volume_from_path(path: str | Path) -> Volume:
    path = Path(path).expanduser()
    if path.suffix.lower() != ".mhd":
        raise ValueError("Indica la ruta de un archivo .mhd (con su .raw en la misma carpeta)")
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}")
    return read_mhd(path)


def run_detection(volume: Volume, weights: Path | None = None, roi=(192, 192, 80)):
    """Detecciones del RetinaNet de MONAI (centros LPS en mm) y segundos que tardó."""
    import torch

    from deeplung.detect import detect, load_pretrained

    weights = WEIGHTS if weights is None else weights
    if not Path(weights).exists():
        raise FileNotFoundError(f"Faltan los pesos del detector en {weights}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    detector = load_pretrained(weights, device, roi)
    try:
        centers, sizes, scores = detect(detector, volume, device)
    finally:
        # Se suelta la GPU al terminar: el panel puede quedar abierto mucho tiempo
        del detector
        if device.type == "cuda":
            torch.cuda.empty_cache()
    table = pd.DataFrame(
        np.column_stack([np.round(centers, 3), np.round(sizes, 2), scores]).reshape(-1, 7),
        columns=COLUMNS,
    )
    return table.sort_values("probability", ascending=False, ignore_index=True), (
        time.perf_counter() - start
    )


# Una sola detección a la vez en este proceso, aunque haya varias pestañas del navegador
# abiertas: dos a la vez no caben en la GPU de 4 GB ni en la RAM libre.
_DETECTOR_LOCK = threading.Lock()


class AnalysisJob:
    """Lee un estudio y corre el detector en un hilo aparte de la página.

    Streamlit corta la ejecución de una página cuando se cambia de pestaña; este hilo sigue y
    la página toma el resultado al volver. Por eso aquí no se llama a funciones de Streamlit.
    ``load`` es una función sin argumentos que devuelve el volumen.
    """

    def __init__(self, study_id: str, label: str, load):
        self.study_id = study_id
        self.label = label
        self.stage = "en cola"
        self.result: dict | None = None
        self.error: str | None = None
        self.seen = False  # la página ya mostró el resultado
        self.notified = False  # ya se avisó en otra pestaña que terminó
        self._start = time.monotonic()
        self._end: float | None = None
        self._thread = threading.Thread(
            target=self._run, args=(load,), name="deeplung-analisis", daemon=True
        )
        self._thread.start()

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    def elapsed(self) -> float:
        end = time.monotonic() if self._end is None else self._end
        return end - self._start

    def wait(self, timeout: float | None = None) -> bool:
        """Espera a que termine; devuelve si terminó."""
        self._thread.join(timeout)
        return self.done

    def _run(self, load) -> None:
        try:
            if _DETECTOR_LOCK.locked():
                self.stage = "esperando a que termine otro análisis"
            with _DETECTOR_LOCK:
                self.stage = "leyendo el volumen"
                volume = load()
                self.stage = "buscando nódulos"
                detections, seconds = run_detection(volume)
            self.result = {
                "id": self.study_id,
                "volume": volume,
                "raw": detections,
                "seconds": seconds,
            }
        except (ValueError, FileNotFoundError, KeyError) as error:
            self.error = str(error)
        except Exception as error:  # en un hilo, un error sin atrapar no llegaría a la página
            traceback.print_exc()
            self.error = f"Error inesperado ({type(error).__name__}): {error}"
        finally:
            self._end = time.monotonic()


def detection_marks(detections: pd.DataFrame) -> list[dict]:
    """Marcas del visor: sin anotaciones no hay aciertos ni falsos positivos, solo candidatos."""
    return [
        {
            "xyz": [r.coordX, r.coordY, r.coordZ],
            "diameter": float(np.mean([r.sizeX, r.sizeY])),
            "color": COLOR,
            "text": f"{i + 1}: {r.probability:.2f}",
            "kind": "detección",
            "status": "candidato",
            "shape": "square",
            "below": True,
        }
        for i, r in enumerate(detections.itertuples())
    ]


def detector_busy(runs) -> str | None:
    """Nombre de una corrida del detector en curso (actualizada hace menos de 10 minutos)."""
    now = time.time()
    for run in runs:
        if not run.finished and run.last_update and now - run.last_update < 600:
            return run.name
    return None


def training_busy(outputs: Path | None = None) -> str | None:
    """Nombre de un entrenamiento en curso (ResNet o detector propio), o None.

    En curso: su history.csv cambió hace menos de 10 minutos y aún no tiene metrics.json.
    """
    if outputs is None:
        from deeplung import panel  # se lee al llamar, para que las pruebas lo puedan cambiar

        outputs = panel.RUNS.parent
    now = time.time()
    patterns = ("runs/*/fold*/history.csv", "detector_entrenado/*/history.csv")
    for history in (h for pattern in patterns for h in outputs.glob(pattern)):
        run = (
            history.parent
            if history.parent.parent.name == "detector_entrenado"
            else (history.parent.parent)
        )
        if not (run / "metrics.json").exists() and now - history.stat().st_mtime < 600:
            return run.name
    return None


def dicom_blocked(series) -> str | None:
    """Motivo para no abrir una serie DICOM sin anonimizar fuera del hospital, o None.

    Un equipo se marca como del hospital con DEEPLUNG_SITE=hospital (ver data/privacy.py). Las
    series de un conjunto público ya anonimizado por su archivo, como LIDC-IDRI, no se bloquean.
    """
    if public_dicom_source(series.uid):
        return None
    if series.identifiers and not hospital_site():
        return (
            "Este DICOM conserva campos con datos del paciente ("
            + ", ".join(series.identifiers)
            + "). Fuera de un equipo del hospital solo se pueden analizar estudios "
            "anonimizados. Anonimízalo dentro del hospital según el protocolo."
        )
    return None
