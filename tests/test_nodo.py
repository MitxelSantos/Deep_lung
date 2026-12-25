"""Nodo de investigación: recepción por red DICOM, espera, análisis y protecciones.

Un nodo real escucha en 127.0.0.1 (puerto libre que elige el sistema) y un PACS simulado le
envía series sintéticas. El detector se reemplaza por un analizador que lee el volumen con el
lector del proyecto, así que no hace falta GPU ni datos.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pynetdicom")
from pydicom import dcmread  # noqa: E402
from pydicom.uid import (  # noqa: E402
    ExplicitVRLittleEndian,
    JPEGBaseline8Bit,
    RLELossless,
    generate_uid,
)
from test_dicom import make_slice  # noqa: E402

from deeplung import analysis  # noqa: E402
from deeplung import node as nodo  # noqa: E402
from deeplung.data import dicom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIDC = "1.3.6.1.4.1.14519.5.2.1.6279.6001."
ORIGIN = np.array([-40.0, 20.0, -120.0])


def write_series(folder, n=20, start=0, uid=None, patient=None, image_type=None, compress=None):
    folder.mkdir(parents=True, exist_ok=True)
    uid = uid or generate_uid()
    for k in range(start, start + n):
        ds = dcmread(make_slice(k, uid, ORIGIN, patient=patient))
        if image_type:
            ds.ImageType = image_type
        if compress:
            ds.compress(compress)
        ds.save_as(folder / f"corte{k}.dcm", enforce_file_format=True)
    return uid


class Analyzer:
    """Lee el volumen como lo haría el detector y devuelve dos detecciones fijas."""

    def __init__(self):
        self.volumes = []

    def __call__(self, files):
        self.volumes.append(dicom.read_series(dicom.find_series(files)[0], min_slices=1))
        rows = [[1.0, 2.0, 3.0, 5.0, 5.0, 5.0, 0.9], [4.0, 5.0, 6.0, 4.0, 4.0, 4.0, 0.3]]
        return {"detecciones": pd.DataFrame(rows, columns=analysis.COLUMNS), "fabricante": "X"}


@pytest.fixture
def start(tmp_path):
    servers = []

    def start(folder=None, **options):
        analyzer = options.pop("analyzer", None) or Analyzer()
        correction = options.pop("correction", None)
        tls = options.pop("tls", None)
        options = {"quiet": 0.0, "min_free_gb": 0} | options
        config = nodo.NodeConfig(folder or tmp_path / "nodo", **options)
        node = nodo.Node(config, analyzer=analyzer, correction=correction)
        server = node.serve("127.0.0.1", 0, tls=tls)  # puerto libre
        servers.append(server)
        return node, server.server_address[1], analyzer

    yield start
    for server in servers:
        server.shutdown()


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture(scope="module")
def certs(tmp_path_factory):
    """Autoridad de prueba con los certificados del nodo y del PACS simulado."""
    pytest.importorskip("cryptography")
    folder = tmp_path_factory.mktemp("certificados")
    return load_script("certificados_prueba").make_test_certificates(folder)


def send(folder, port, **options):
    return nodo.send_files(nodo.read_headers(dicom.files_in(folder)), port=port, **options)


def stored_files(node):
    return [p for p in Path(node.config.folder).rglob("*") if p.is_file()]


@pytest.mark.parametrize("compress", [None, RLELossless], ids=["sin_comprimir", "rle"])
def test_a_series_is_received_analyzed_and_its_dicom_deleted(start, tmp_path, compress):
    uid = write_series(tmp_path / "envio", compress=compress)
    node, port, analyzer = start()
    assert send(tmp_path / "envio", port) == {"aceptado": 20}
    assert node.snapshot()["pendientes"][0][1] == 20

    [result] = node.process_ready()
    assert result["estado"] == "analizada" and result["cortes"] == 20
    assert result["sintaxis"] == [(compress or ExplicitVRLittleEndian).name]
    # Llegó el mismo volumen que se envió, también comprimido
    expected = dicom.read_folder(tmp_path / "envio")
    assert np.array_equal(analyzer.volumes[0].array, expected.array)
    assert np.allclose(analyzer.volumes[0].origin, expected.origin)

    key = nodo.pseudonym(node.key, uid)
    saved = json.loads((node.results / f"{key}.json").read_text(encoding="utf-8"))
    assert saved["detecciones"] == saved["detecciones_sin_corregir"] and not saved["correccion"]
    log = pd.read_csv(node.log)
    assert log[["cortes", "detecciones", "detecciones_05"]].values.tolist() == [[20, 2, 1]]
    # Los DICOM se borran después del análisis, y ningún nombre ni archivo lleva el UID
    assert not any(node.reception.iterdir()) and not any(node.processing.iterdir())
    for path in stored_files(node):
        assert uid not in str(path) and uid not in path.read_text(encoding="utf-8")


def test_the_position_correction_is_applied_and_the_raw_result_kept(start, tmp_path):
    write_series(tmp_path / "envio")
    shift = {"x": {"pendiente": 0.0, "constante": 1.0}}
    shift |= {axis: {"pendiente": 0.0, "constante": 0.0} for axis in "yz"}
    node, port, _ = start(correction=shift)
    send(tmp_path / "envio", port)
    [result] = node.process_ready()
    assert result["correccion"]
    # 1 mm en RAS hacia +x es 1 mm hacia -x en LPS: el centro corregido queda 1 mm más allá
    corrected, raw = result["detecciones"][0], result["detecciones_sin_corregir"][0]
    assert corrected["coordX"] == pytest.approx(raw["coordX"] + 1.0)


def test_identified_studies_are_refused_without_writing_even_in_the_hospital(
    start, tmp_path, monkeypatch
):
    write_series(tmp_path / "envio", patient="Paciente^Real")
    node, port, _ = start()
    monkeypatch.delenv("DEEPLUNG_SITE", raising=False)
    assert send(tmp_path / "envio", port) == {"rechazado (0xC000)": 20}
    monkeypatch.setenv("DEEPLUNG_SITE", "hospital")  # el anonimizador va antes del nodo
    assert send(tmp_path / "envio", port) == {"rechazado (0xC000)": 20}
    assert node.counts == {"rechazados (conserva datos del paciente; anonimizar antes)": 40}
    assert [p.name for p in stored_files(node)] == ["clave_seudonimos.txt"]
    assert node.process_ready() == []


def test_public_lidc_series_are_accepted_with_their_dummy_identity(start, tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPLUNG_SITE", raising=False)
    write_series(tmp_path / "envio", uid=LIDC + "12345", patient="LIDC-IDRI-0001")
    node, port, _ = start()
    assert send(tmp_path / "envio", port) == {"aceptado": 20}


def test_only_the_allowed_caller_and_the_right_called_title_get_in(start, tmp_path):
    write_series(tmp_path / "envio", n=2)
    node, port, _ = start()
    assert nodo.echo(port=port)
    assert not nodo.echo(port=port, calling_ae="OTRO_EQUIPO")
    with pytest.raises(ConnectionError):
        send(tmp_path / "envio", port, calling_ae="OTRO_EQUIPO")
    with pytest.raises(ConnectionError):
        send(tmp_path / "envio", port, called_ae="OTRO_NODO")
    assert not node.pending


def test_localizers_are_accepted_but_not_stored(start, tmp_path):
    write_series(tmp_path / "envio", image_type=["ORIGINAL", "PRIMARY", "LOCALIZER"])
    node, port, _ = start()
    assert send(tmp_path / "envio", port) == {"aceptado": 20}  # el PACS no debe reintentar
    assert node.counts == {"descartados (localizador)": 20}
    assert node.process_ready() == []


def test_only_lossless_syntaxes_are_offered():
    accepted = nodo.accepted_syntaxes()
    assert RLELossless in accepted and JPEGBaseline8Bit not in accepted
    assert all(s in nodo.LOSSLESS_SYNTAXES for s in accepted)


def test_late_slices_open_a_new_reception_and_both_results_are_kept(start, tmp_path):
    uid = write_series(tmp_path / "primero")
    write_series(tmp_path / "tarde", n=5, start=20, uid=uid)
    node, port, _ = start()
    send(tmp_path / "primero", port)
    node.process_ready()
    send(tmp_path / "tarde", port)
    [late] = node.process_ready()
    key = nodo.pseudonym(node.key, uid)
    assert late["cortes"] == 5
    assert sorted(p.name for p in node.results.iterdir()) == [f"{key}.2.json", f"{key}.json"]


def test_pending_series_are_resumed_after_a_restart(start, tmp_path):
    uid = write_series(tmp_path / "envio")
    node, port, _ = start(quiet=3600.0)
    send(tmp_path / "envio", port)
    assert node.process_ready() == []  # aún esperando más cortes cuando se apagó

    again, _, analyzer = start(quiet=0.0)  # misma carpeta y misma clave
    [result] = again.process_ready()
    assert result["seudonimo"] == nodo.pseudonym(node.key, uid) and result["cortes"] == 20
    assert analyzer.volumes[0].array.shape[0] == 20


def test_analysis_errors_are_recorded_without_their_details(start, tmp_path):
    def broken(files):
        raise KeyError("Paciente^Real")  # un error inesperado podría llevar un valor

    write_series(tmp_path / "envio")
    node, port, _ = start(analyzer=broken)
    send(tmp_path / "envio", port)
    [result] = node.process_ready()
    assert result["estado"] == "error" and result["motivo"] == "error inesperado (KeyError)"
    assert all("Paciente" not in p.read_text(encoding="utf-8") for p in stored_files(node))


def test_the_live_view_renders(start, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "nodo_script", ROOT / "scripts/nodo_investigacion.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    write_series(tmp_path / "envio")
    node, port, _ = start()
    send(tmp_path / "envio", port)
    from rich.console import Console

    console = Console(record=True, width=120)
    console.print(script.view(node))
    node.process_ready()
    console.print(script.view(node))
    text = console.export_text()
    assert "En recepción" in text and "analizada" in text


def test_the_live_status_for_the_panel_has_only_pseudonyms_and_counts(start, tmp_path):
    import time

    from deeplung import panel

    uid = write_series(tmp_path / "envio")
    write_series(tmp_path / "con_nombre", patient="Perez^Juan")
    node, port, _ = start()
    send(tmp_path / "envio", port)
    send(tmp_path / "con_nombre", port)
    stop = node.start_status(port=port, every=0.05)
    deadline = time.time() + 10
    while not node.status_path.exists() and time.time() < deadline:
        time.sleep(0.05)
    status = json.loads(node.status_path.read_text(encoding="utf-8"))
    assert not status["detenido"] and status["puerto"] == port
    assert status["tls"] == "sin cifrar"
    assert status["pendientes"][0]["serie"] == nodo.pseudonym(node.key, uid)
    assert status["pendientes"][0]["cortes"] == 20
    counts = status["conteos"]
    assert counts["recibidos"] == 20
    assert sum(n for k, n in counts.items() if k.startswith("rechazados")) == 20
    assert panel.load_node("nodo", root=tmp_path).alive

    stop()  # al detenerse queda marcado, y el panel lo ve detenido
    text = node.status_path.read_text(encoding="utf-8")
    assert json.loads(text)["detenido"]
    assert uid not in text and "Perez" not in text
    state = panel.load_node("nodo", root=tmp_path)
    assert not state.alive and state.reception == [(nodo.pseudonym(node.key, uid), 20)]


def test_tls_with_client_certificates_receives_the_same_series(start, tmp_path, certs):
    write_series(tmp_path / "envio")
    tls = nodo.server_tls(certs["nodo.pem"], certs["nodo.key"], client_ca=certs["ca.pem"])
    node, port, analyzer = start(tls=tls)
    client = nodo.client_tls(certs["ca.pem"], certs["cliente.pem"], certs["cliente.key"])
    assert nodo.echo(port=port, tls=(client, "127.0.0.1"))
    assert send(tmp_path / "envio", port, tls=(client, "localhost")) == {"aceptado": 20}
    [result] = node.process_ready()
    assert result["estado"] == "analizada"
    expected = dicom.read_folder(tmp_path / "envio")
    assert np.array_equal(analyzer.volumes[0].array, expected.array)  # TLS no cambia nada
    node.write_status(port=port)
    status = json.loads(node.status_path.read_text(encoding="utf-8"))
    assert status["tls"] == "TLS, con certificado de quien envía"


def test_tls_refuses_plain_uncertified_and_foreign_connections(start, tmp_path, certs):
    other = load_script("certificados_prueba").make_test_certificates(tmp_path / "otra")
    write_series(tmp_path / "envio")
    tls = nodo.server_tls(certs["nodo.pem"], certs["nodo.key"], client_ca=certs["ca.pem"])
    node, port, _ = start(tls=tls)
    ours = (certs["cliente.pem"], certs["cliente.key"])
    attempts = {
        "sin cifrar": None,
        "sin certificado propio": (nodo.client_tls(certs["ca.pem"]), "127.0.0.1"),
        "certificado de otra autoridad": (
            nodo.client_tls(certs["ca.pem"], other["cliente.pem"], other["cliente.key"]),
            "127.0.0.1",
        ),
        "nodo de otra autoridad": (nodo.client_tls(other["ca.pem"], *ours), "127.0.0.1"),
        "otro nombre de nodo": (nodo.client_tls(certs["ca.pem"], *ours), "otro-equipo"),
    }
    for name, attempt in attempts.items():
        assert not nodo.echo(port=port, tls=attempt), name
        with pytest.raises(ConnectionError):
            send(tmp_path / "envio", port, tls=attempt)
    assert not any(node.reception.iterdir())  # nada llegó a guardarse
    assert "recibidos" not in node.snapshot()["conteos"]


def test_the_sender_script_refuses_identified_studies_outside_the_hospital(start, tmp_path):
    write_series(tmp_path / "envio", n=3, patient="Paciente^Real")
    node, port, _ = start()
    env = {k: v for k, v in __import__("os").environ.items() if k != "DEEPLUNG_SITE"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/enviar_dicom.py"), str(tmp_path / "envio")]
        + ["--puerto", str(port)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env | {"PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )
    assert result.returncode != 0 and "conservan datos del paciente" in result.stderr
    assert node.counts == {} and not node.pending
