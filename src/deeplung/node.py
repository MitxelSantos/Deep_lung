"""Nodo de investigación en modo silencioso: recibe copias de TC por la red DICOM y las analiza.

El PACS envía (C-STORE) las series de tórax a este equipo. Una serie se da por completa cuando
pasan ``quiet`` segundos sin cortes nuevos: entonces se lee con el lector del proyecto, se corre
el detector y el resultado queda en la carpeta del nodo. Nada vuelve al PACS ni al radiólogo.
Es software de investigación, no un dispositivo médico.

Protecciones (ver docs/datos_clinicos.md):

- Solo acepta asociaciones de los AE Title permitidos (el del PACS) dirigidas a su AE Title.
- Solo acepta TC (CT Image Storage) en sintaxis sin pérdida que este equipo sabe decodificar.
- Rechaza, sin escribirlos, los cortes que conservan datos del paciente, también en un equipo
  del hospital: el protocolo pone el anonimizador antes del nodo. Acepta los anonimizados y los
  de conjuntos públicos ya anonimizados por su archivo (LIDC-IDRI).
- Carpetas, archivos, registro y resultados usan seudónimos (HMAC con una clave que no sale del
  nodo), nunca UID, nombres ni fechas del estudio.
- Al terminar el análisis borra los DICOM recibidos, salvo que se pida conservarlos.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import secrets
import shutil
import ssl
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import (
    UID,
    CTImageStorage,
    DeflatedExplicitVRLittleEndian,
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEG2000Lossless,
    JPEGLossless,
    JPEGLosslessSV1,
    JPEGLSLossless,
    RLELossless,
)
from pynetdicom import AE, evt
from pynetdicom.sop_class import Verification

from deeplung.data.privacy import (
    public_dicom_source,
    remaining_identifiers,
    series_exclusion,
)

CALLED_AE = "DEEPLUNG"
SIMULATED_PACS = "PACS_SIMULADO"
PORT = 11112
NOTICE = "Herramienta de investigación, no es un dispositivo médico: no se usa para decidir."

# Sin pérdida: la compresión con pérdida cambia las HU que ve el detector
LOSSLESS_SYNTAXES = (
    ImplicitVRLittleEndian,
    ExplicitVRLittleEndian,
    DeflatedExplicitVRLittleEndian,
    ExplicitVRBigEndian,  # retirada, pero algunos equipos viejos la usan
    RLELossless,
    JPEGLossless,
    JPEGLosslessSV1,
    JPEGLSLossless,
    JPEG2000Lossless,
)
LOG_FIELDS = [
    "completada",
    "seudonimo",
    "cortes",
    "estado",
    "motivo",
    "segundos",
    "detecciones",
    "detecciones_05",
]


def server_tls(cert: Path, key: Path, client_ca: Path | None = None) -> ssl.SSLContext:
    """TLS del nodo (1.2 o más): su certificado y clave.

    Con ``client_ca`` exige además el certificado de quien envía, firmado por esa autoridad:
    así solo el anonimizador del hospital puede conectarse, aunque alguien copie su AE Title.
    """
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    if client_ca:
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(client_ca)
    return context


def client_tls(ca: Path, cert: Path | None = None, key: Path | None = None) -> ssl.SSLContext:
    """TLS de quien envía: confía solo en la autoridad ``ca`` y comprueba el nombre del nodo.

    ``cert`` y ``key`` son el certificado propio, para un nodo que lo exige.
    """
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca))
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    if cert:
        context.load_cert_chain(cert, key)
    return context


def tls_mode(context: ssl.SSLContext | None) -> str:
    if context is None:
        return "sin cifrar"
    if context.verify_mode == ssl.CERT_REQUIRED:
        return "TLS, con certificado de quien envía"
    return "TLS"


def accepted_syntaxes() -> list[UID]:
    """Sintaxis sin pérdida que este equipo puede leer (las comprimidas, si hay decodificador)."""
    from pydicom.pixels import get_decoder

    accepted = []
    for syntax in LOSSLESS_SYNTAXES:
        if syntax.is_compressed:
            try:
                if not get_decoder(syntax).is_available:
                    continue
            except NotImplementedError:
                continue
        accepted.append(syntax)
    return accepted


def load_key(path: Path) -> bytes:
    """Clave de los seudónimos. Se crea la primera vez y no debe salir del nodo: sin ella no
    se puede volver a enlazar un seudónimo con su estudio."""
    if path.exists():
        return bytes.fromhex(path.read_text(encoding="ascii").strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    with open(path, "x", encoding="ascii") as f:  # nunca sobrescribe una clave existente
        f.write(key.hex())
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return key


def pseudonym(key: bytes, uid: str) -> str:
    return hmac.new(key, uid.encode(), hashlib.sha256).hexdigest()[:16]


def analyze_files(files: list[Path], roi=(192, 192, 80)) -> dict:
    """Analizador por defecto: lee la serie con el lector del proyecto y corre el detector."""
    from deeplung.analysis import run_detection
    from deeplung.data.dicom import find_series, read_series

    series = find_series(files)
    if not series:
        raise ValueError("No llegaron cortes de TC legibles")
    volume = read_series(series[0])
    detections, seconds = run_detection(volume, roi=roi)
    header = dcmread(files[0], stop_before_pixels=True)
    return {
        "detecciones": detections,
        "espaciado_mm": [round(float(v), 3) for v in volume.spacing],
        "fabricante": str(header.get("Manufacturer", "") or ""),
        "modelo": str(header.get("ManufacturerModelName", "") or ""),
        "segundos_detector": round(seconds, 1),
    }


@dataclass
class NodeConfig:
    folder: Path
    ae_title: str = CALLED_AE
    allowed_callers: tuple[str, ...] = (SIMULATED_PACS,)
    quiet: float = 30.0  # segundos sin cortes nuevos para dar una serie por completa
    keep_dicom: bool = False
    min_free_gb: float = 2.0


@dataclass
class Batch:
    last: float
    received: int = 0
    syntaxes: set[str] = field(default_factory=set)


class Node:
    """Recepción, espera y análisis de series. El análisis corre de a una (una sola GPU)."""

    def __init__(
        self,
        config: NodeConfig,
        analyzer: Callable[[list[Path]], dict] | None = None,
        correction: dict | None = None,
        on_event: Callable[[str], None] | None = None,
    ):
        self.config = config
        self.analyzer = analyzer or analyze_files
        self.correction = correction
        self.on_event = on_event or (lambda message: None)
        folder = Path(config.folder)
        self.reception = folder / "recepcion"
        self.processing = folder / "procesando"
        self.results = folder / "resultados"
        self.kept = folder / "conservados"
        self.log = folder / "registro.csv"
        self.status_path = folder / "estado.json"  # para la página «Nodo» del panel
        self.tls = tls_mode(None)
        for path in (self.reception, self.processing, self.results):
            path.mkdir(parents=True, exist_ok=True)
        self.key = load_key(folder / "clave_seudonimos.txt")
        self.lock = threading.Lock()
        self.pending: dict[str, Batch] = {}
        self.counts: Counter = Counter()
        self.current: tuple[str, float] | None = None
        self.recent: deque = deque(maxlen=8)
        # Lo que quedó de una ejecución anterior (corte de luz, Ctrl+C) se retoma
        self._leftovers = [
            (d.name.split("_")[0], set(), d)
            for d in sorted(self.processing.iterdir())
            if d.is_dir()
        ]
        now = time.time()
        for d in self.reception.iterdir():
            if d.is_dir():
                self.pending[d.name] = Batch(last=now, received=sum(1 for _ in d.glob("*.dcm")))

    # Recepción (corre en los hilos de pynetdicom, uno por asociación)

    def handle_store(self, event):
        ds = event.dataset
        series_uid = str(ds.get("SeriesInstanceUID", "") or "")
        instance_uid = str(ds.get("SOPInstanceUID", "") or "")
        if not series_uid or not instance_uid:
            return self._reject("sin UID de serie o de imagen")
        if reasons := series_exclusion(ds):
            # Se acepta sin guardarla para que el PACS no la reintente: no es una serie axial
            self._count(f"descartados ({reasons[0]})")
            return 0x0000
        if not public_dicom_source(series_uid) and remaining_identifiers(ds):
            return self._reject("conserva datos del paciente; anonimizar antes")
        if shutil.disk_usage(self.reception).free < self.config.min_free_gb * 1e9:
            return self._reject("sin espacio en disco", status=0xA700)
        data = event.encoded_dataset()
        key = pseudonym(self.key, series_uid)
        name = pseudonym(self.key, instance_uid) + ".dcm"
        syntax = UID(str(event.file_meta.TransferSyntaxUID)).name
        with self.lock:
            folder = self.reception / key
            new = key not in self.pending
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(data)  # un reenvío del mismo corte lo reemplaza
            batch = self.pending.setdefault(key, Batch(last=time.time()))
            batch.last = time.time()
            batch.received += 1
            batch.syntaxes.add(syntax)
            self.counts["recibidos"] += 1
        if new:
            self.on_event(f"Recibiendo la serie {key}")
        return 0x0000

    def _count(self, what: str) -> None:
        with self.lock:
            self.counts[what] += 1

    def _reject(self, reason: str, status: int = 0xC000):
        self._count(f"rechazados ({reason})")
        response = Dataset()
        response.Status = status
        response.ErrorComment = reason[:64]
        return response

    # Análisis (corre en el hilo principal)

    def process_ready(self, now: float | None = None) -> list[dict]:
        """Analiza las series completas, de a una. Devuelve sus resultados."""
        now = time.time() if now is None else now
        with self.lock:
            batches, self._leftovers = self._leftovers, []
            for key in [k for k, b in self.pending.items() if now - b.last >= self.config.quiet]:
                # Se mueve antes de analizar: un corte que llegue tarde abre otra recepción
                target = self.processing / f"{key}_{time.time_ns()}"
                try:
                    (self.reception / key).rename(target)
                except OSError:  # en Windows, un antivirus puede tener la carpeta abierta
                    continue  # se reintenta en la próxima vuelta
                batches.append((key, self.pending.pop(key).syntaxes, target))
        return [self._analyze(*batch) for batch in batches]

    def _analyze(self, key: str, syntaxes: set[str], folder: Path) -> dict:
        files = sorted(folder.glob("*.dcm"))
        start = time.time()
        self.current = (key, start)
        self.on_event(f"Analizando la serie {key} ({len(files)} cortes)")
        result = {
            "seudonimo": key,
            "completada": datetime.now().astimezone().isoformat(timespec="seconds"),  # con su zona
            "cortes": len(files),
            "sintaxis": sorted(syntaxes),
            "aviso": NOTICE,
        }
        try:
            found = self.analyzer(files)
        except (ValueError, FileNotFoundError) as error:  # mensajes del lector, sin datos
            result |= {"estado": "error", "motivo": str(error)}
        except Exception as error:  # el nodo sigue recibiendo; el detalle queda en la consola
            result |= {"estado": "error", "motivo": f"error inesperado ({type(error).__name__})"}
            self.on_event(f"Error inesperado en {key}: {type(error).__name__}")
        else:
            raw = found.pop("detecciones")
            corrected = raw
            if self.correction:
                from deeplung.analysis import apply_correction

                corrected = apply_correction(raw, self.correction)
            result |= {
                "estado": "analizada",
                "motivo": "",
                **found,
                "correccion": bool(self.correction),
                "detecciones": _records(corrected),
                "detecciones_sin_corregir": _records(raw),
            }
        finally:
            self.current = None
        result["segundos"] = round(time.time() - start, 1)
        self._result_path(key).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._write_log(result)
        if self.config.keep_dicom:
            self.kept.mkdir(parents=True, exist_ok=True)
            folder.rename(self.kept / folder.name)
        else:
            shutil.rmtree(folder, ignore_errors=True)
        self.recent.appendleft(result)
        self.on_event(_summary(result))
        return result

    def _result_path(self, key: str) -> Path:
        path, n = self.results / f"{key}.json", 2
        while path.exists():  # la misma serie enviada otra vez no borra su resultado anterior
            path, n = self.results / f"{key}.{n}.json", n + 1
        return path

    def _write_log(self, result: dict) -> None:
        detections = result.get("detecciones", [])
        row = {name: result.get(name, "") for name in LOG_FIELDS}
        row["detecciones"] = len(detections)
        row["detecciones_05"] = sum(d["probability"] >= 0.5 for d in detections)
        new = not self.log.exists()
        with open(self.log, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)

    # Red

    def application_entity(self) -> AE:
        ae = AE(ae_title=self.config.ae_title)
        ae.add_supported_context(CTImageStorage, accepted_syntaxes())
        ae.add_supported_context(Verification)  # C-ECHO, para probar la conexión
        ae.require_calling_aet = list(self.config.allowed_callers)
        ae.require_called_aet = True
        return ae

    def serve(
        self, address: str = "127.0.0.1", port: int = PORT, tls: ssl.SSLContext | None = None
    ):
        """Arranca el receptor en otro hilo. Devuelve el servidor (``shutdown()`` lo detiene).

        Con ``tls`` (ver ``server_tls``) solo acepta conexiones cifradas.
        """
        self.tls = tls_mode(tls)
        return self.application_entity().start_server(
            (address, port),
            block=False,
            ssl_context=tls,
            evt_handlers=[(evt.EVT_C_STORE, self.handle_store)],
        )

    def snapshot(self) -> dict:
        now = time.time()
        with self.lock:
            pending = [(k, b.received, now - b.last) for k, b in self.pending.items()]
            counts = dict(self.counts)
        current = (self.current[0], now - self.current[1]) if self.current else None
        return {"pendientes": pending, "analizando": current, "conteos": counts}

    def write_status(self, *, port: int | None = None, stopped: bool = False) -> None:
        """Estado en vivo en estado.json, para el panel. Solo seudónimos y conteos."""
        snapshot = self.snapshot()
        current = snapshot["analizando"]
        status = {
            "actualizado": time.time(),
            "detenido": stopped,
            "ae_title": self.config.ae_title,
            "puerto": port,
            "permitidos": list(self.config.allowed_callers),
            "espera_s": self.config.quiet,
            "correccion": bool(self.correction),
            "tls": self.tls,
            "pendientes": [
                {"serie": key, "cortes": received, "sin_cortes_s": round(idle, 1)}
                for key, received, idle in snapshot["pendientes"]
            ],
            "analizando": None
            if current is None
            else {"serie": current[0], "desde_s": round(current[1], 1)},
            "conteos": snapshot["conteos"],
        }
        partial = self.status_path.with_suffix(".tmp")
        try:  # se escribe aparte y se reemplaza: el panel nunca lee un archivo a medias
            partial.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(partial, self.status_path)
        except OSError:  # en Windows falla si el panel lo está leyendo; va en la próxima vuelta
            pass

    def start_status(self, port: int | None = None, every: float = 2.0) -> Callable[[], None]:
        """Escribe el estado cada ``every`` segundos en otro hilo, también mientras analiza.

        Devuelve la función que lo detiene; al detenerse deja el estado marcado como detenido.
        """
        stop = threading.Event()

        def loop() -> None:
            while not stop.is_set():
                self.write_status(port=port)
                stop.wait(every)
            self.write_status(port=port, stopped=True)

        thread = threading.Thread(target=loop, name="deeplung-estado", daemon=True)
        thread.start()

        def stop_writer() -> None:
            stop.set()
            thread.join(timeout=10)

        return stop_writer


def _records(detections: pd.DataFrame) -> list[dict]:
    return detections.round(4).to_dict(orient="records")


def _summary(result: dict) -> str:
    if result["estado"] != "analizada":
        return f"Serie {result['seudonimo']}: {result['estado']}, {result['motivo']}"
    detections = result["detecciones"]
    high = sum(d["probability"] >= 0.5 for d in detections)
    return (
        f"Serie {result['seudonimo']}: {len(detections)} detecciones, {high} con puntaje de "
        f"0,5 o más, en {result['segundos']:.0f} s"
    )


# Envío (el PACS simulado de las pruebas y de scripts/enviar_dicom.py)


def read_headers(files: Iterable[Path], on_read: Callable[[], None] | None = None) -> list:
    """(archivo, clase SOP, sintaxis, conserva datos del paciente) de cada DICOM.

    Los archivos que no son DICOM se saltan. Los cortes de conjuntos públicos ya anonimizados
    por su archivo (LIDC-IDRI) no cuentan como identificados.
    """
    headers = []
    for path in files:
        try:
            ds = dcmread(path, stop_before_pixels=True)
            sop, syntax = str(ds.SOPClassUID), str(ds.file_meta.TransferSyntaxUID)
        except (InvalidDicomError, AttributeError, OSError):
            sop = None
        if sop:
            public = public_dicom_source(str(ds.get("SeriesInstanceUID", "") or ""))
            headers.append((path, sop, syntax, bool(not public and remaining_identifiers(ds))))
        if on_read:
            on_read()
    return headers


def describe_status(code: int | None) -> str:
    if code is None:
        return "sin respuesta"
    if code == 0x0000 or code in (0xB000, 0xB006, 0xB007):
        return "aceptado"
    return f"rechazado (0x{code:04X})"


def send_files(
    headers: list,
    host: str = "127.0.0.1",
    port: int = PORT,
    called_ae: str = CALLED_AE,
    calling_ae: str = SIMULATED_PACS,
    on_sent: Callable[[str], None] | None = None,
    tls: tuple[ssl.SSLContext, str] | None = None,
) -> Counter:
    """Envía por C-STORE en una sola asociación. Devuelve cuántos cortes tuvieron cada estado.

    ``tls`` es (contexto de ``client_tls``, nombre del nodo en su certificado).
    """
    contexts = sorted({(sop, syntax) for _, sop, syntax, _ in headers})
    if len(contexts) > 128:
        raise ValueError("Demasiadas combinaciones de clase y sintaxis para una asociación")
    ae = AE(ae_title=calling_ae)
    for sop, syntax in contexts:
        ae.add_requested_context(sop, syntax)
    assoc = ae.associate(host, port, ae_title=called_ae, tls_args=tls)
    if not assoc.is_established:
        hint = "; revisa los certificados y que los dos usen TLS" if tls else ""
        raise ConnectionError(
            f"El nodo {called_ae} en {host}:{port} rechazó la asociación o no responde{hint}"
        )
    statuses: Counter = Counter()
    try:
        for path, *_ in headers:
            try:
                response = assoc.send_c_store(path)
                state = describe_status(response.Status if "Status" in response else None)
            except ValueError:  # el nodo no aceptó esa clase o sintaxis
                state = "formato no aceptado"
            statuses[state] += 1
            if on_sent:
                on_sent(state)
            if not assoc.is_established:
                break
    finally:
        if assoc.is_established:
            assoc.release()
    return statuses


def echo(
    host: str = "127.0.0.1",
    port: int = PORT,
    called_ae=CALLED_AE,
    calling_ae=SIMULATED_PACS,
    tls: tuple[ssl.SSLContext, str] | None = None,
):
    """C-ECHO: True si el nodo acepta la asociación y responde."""
    ae = AE(ae_title=calling_ae)
    ae.add_requested_context(Verification)
    assoc = ae.associate(host, port, ae_title=called_ae, tls_args=tls)
    if not assoc.is_established:
        return False
    try:
        response = assoc.send_c_echo()
        return "Status" in response and response.Status == 0x0000
    finally:
        assoc.release()
