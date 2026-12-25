"""Pruebas del panel de Streamlit con AppTest: sin navegador, sin servidor y sin datos reales.

Cada prueba arma en una carpeta temporal unas corridas falsas, las anotaciones y un estudio
sintético pequeño (.mhd y .raw), y apunta el panel a ellos.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from deeplung import panel  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py")
UID = "1.2.3.4"


def write_study(root: Path) -> None:
    """Estudio de 40x64x64 vóxeles de 1 mm con un nódulo de 6 mm en (32, 32, 20)."""
    data = root / "LUNA/Data"
    data.mkdir(parents=True)
    z, y, x = np.mgrid[:40, :64, :64]
    array = np.full((40, 64, 64), -900, dtype=np.int16)
    array[(x - 32) ** 2 + (y - 32) ** 2 + (z - 20) ** 2 <= 9] = 50
    array.tofile(data / f"{UID}.raw")
    (data / f"{UID}.mhd").write_text(
        "NDims = 3\nDimSize = 64 64 40\nElementType = MET_SHORT\nElementSpacing = 1 1 1\n"
        "Offset = 0 0 0\nTransformMatrix = 1 0 0 0 1 0 0 0 1\n"
        f"ElementDataFile = {UID}.raw\n"
    )


def write_detector_run(outputs: Path, root: Path, finished: bool) -> None:
    run = outputs / "detector/prueba"
    run.mkdir(parents=True)
    total = 1 if finished else 2
    config = {"fold": 0, "roi": [192, 192, 80], "series": total, "root": str(root)}
    (run / "config.json").write_text(json.dumps(config))
    (run / "done.txt").write_text(UID + "\n")
    (run / "times.csv").write_text(f"{UID},100\n")
    (run / "detections.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,sizeX,sizeY,sizeZ,probability\n"
        f"{UID},32.5,32,20,6,6,6,0.95\n{UID},10,50,20,5,5,5,0.7\n"
    )
    if finished:
        all_scans = {"cpm": 0.8, "cpm_ci95": [0.7, 0.9], "froc": {}}
        (run / "metrics.json").write_text(json.dumps({"all_scans": all_scans}))


def write_annotations(folder: Path) -> None:
    folder.mkdir(parents=True)
    header = "seriesuid,coordX,coordY,coordZ,diameter_mm\n"
    (folder / "annotations.csv").write_text(header + f"{UID},32,32,20,6\n")
    (folder / "annotations_excluded.csv").write_text(header)


def write_training_run(outputs: Path) -> None:
    run = outputs / "runs/clasificador"
    (run / "fold0").mkdir(parents=True)
    config = {"model": "resnet29", "split": "patient", "size": 24, "n_folds": 1, "max_epochs": 2}
    (run / "config.json").write_text(json.dumps(config))
    (run / "fold0/history.csv").write_text(
        "epoch,train_loss,val_loss,val_auc,lr,seconds\n1,0.7,0.6,0.80,0.001,1\n"
        "2,0.5,0.4,0.90,0.001,1\n"
    )
    metrics = {
        "all": {
            "auc": 0.91,
            "auc_ci95": [0.88, 0.94],
            "accuracy": 0.85,
            "sensitivity": 0.8,
            "specificity": 0.9,
        },
        "by_dataset": {"luna16": {"auc": 0.95}, "lndb": {"auc": 0.8}},
    }
    (run / "metrics.json").write_text(json.dumps(metrics))


def write_node(outputs: Path, alive: bool) -> None:
    """Carpeta de un nodo con dos análisis (uno con error) y una serie en recepción."""
    node = outputs / "nodo"
    (node / "resultados").mkdir(parents=True)
    (node / "recepcion/abc123").mkdir(parents=True)
    for k in range(3):
        (node / f"recepcion/abc123/{k}.dcm").write_bytes(b"")
    (node / "registro.csv").write_text(
        "completada,seudonimo,cortes,estado,motivo,segundos,detecciones,detecciones_05\n"
        "2026-12-25T08:00:00-05:00,s2,50,error,el lector falló,3.0,0,0\n"
        "2026-12-25T08:05:00-05:00,s1,100,analizada,,90.0,2,1\n",
        encoding="utf-8",
    )
    found = [
        {"coordX": 1, "coordY": 2, "coordZ": 3, "sizeX": 5, "sizeY": 5, "sizeZ": 5},
        {"coordX": 4, "coordY": 5, "coordZ": 6, "sizeX": 4, "sizeY": 4, "sizeZ": 4},
    ]
    found[0]["probability"], found[1]["probability"] = 0.9, 0.2
    result = {
        "seudonimo": "s1",
        "completada": "2026-12-25T08:05:00-05:00",
        "cortes": 100,
        "sintaxis": ["RLE Lossless"],
        "estado": "analizada",
        "motivo": "",
        "fabricante": "GE",
        "modelo": "LightSpeed",
        "espaciado_mm": [0.7, 0.7, 1.25],
        "correccion": True,
        "detecciones": found,
        "segundos": 90.0,
    }
    (node / "resultados/s1.json").write_text(json.dumps(result), encoding="utf-8")
    if alive:
        status = {
            "actualizado": time.time(),
            "detenido": False,
            "ae_title": "DEEPLUNG",
            "puerto": 11112,
            "permitidos": ["PACS_SIMULADO"],
            "espera_s": 30.0,
            "correccion": True,
            "pendientes": [{"serie": "abc123", "cortes": 3, "sin_cortes_s": 4.0}],
            "analizando": {"serie": "s3", "desde_s": 12.0},
            "conteos": {"recibidos": 153, "rechazados (conserva datos del paciente)": 40},
        }
        (node / "estado.json").write_text(json.dumps(status), encoding="utf-8")


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """Apunta el panel a una carpeta temporal vacía y limpia sus cachés."""
    monkeypatch.setattr(panel, "RUNS", tmp_path / "outputs/runs")
    monkeypatch.setattr(panel, "DETECTOR", tmp_path / "outputs/detector")
    monkeypatch.setattr(panel, "ANNOTATIONS", tmp_path / "annotations")
    monkeypatch.setattr(panel, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.delenv("DEEPLUNG_DATOS", raising=False)
    st.cache_data.clear()
    st.cache_resource.clear()
    write_annotations(tmp_path / "annotations")
    yield tmp_path / "outputs"
    st.cache_resource.clear()  # suelta el estudio mapeado en memoria antes de borrar la carpeta


def run_app(page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def finish_analysis(at: AppTest) -> AppTest:
    """El análisis corre en un hilo aparte: espera a que termine y recarga la página."""
    assert at.session_state["analysis_job"].wait(30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_detector_page_without_runs(outputs):
    at = run_app("app_pages/detector.py")
    assert at.info[0].value.startswith("Corre scripts")
    assert not at.metric


def test_detector_run_in_progress(outputs, tmp_path):
    write_study(tmp_path / "datos")
    write_detector_run(outputs, tmp_path / "datos", finished=False)
    at = run_app("app_pages/detector.py")

    shown = metrics(at)
    assert shown["Estudios"] == "1 de 2"
    assert shown["Nódulos encontrados"] == "1 de 1"
    assert shown["CPM parcial"] == "1.000"  # el único nódulo se encuentra con 0,95
    assert len(at.echarts_chart) == 2  # FROC y sensibilidad por tamaño
    assert len(at.image) == 2  # corte completo y acercamiento
    assert any("nódulo encontrado" in m.value for m in at.markdown)  # leyenda
    detections = at.dataframe[-1].value
    assert sorted(detections["resultado"]) == ["acierto", "falso positivo"]

    # Cambiar de ventana y moverse entre cortes no rompe el visor
    at.segmented_control(key="viewer_window").set_value("mediastino").run()
    slider = next(s for s in at.slider if s.key.startswith("viewer_dz_"))
    slider.set_value(3).run()
    assert not at.exception
    assert "+3.0 mm del centro" in at.image[0].captions[0]


def test_threshold_hides_detections(outputs, tmp_path):
    write_study(tmp_path / "datos")
    write_detector_run(outputs, tmp_path / "datos", finished=False)
    at = run_app("app_pages/detector.py")
    at.slider(key="viewer_threshold").set_value(0.99).run()
    assert not at.exception
    summary = next(c.value for c in at.caption if c.value.startswith("Con puntaje desde"))
    assert "0 de 1 nódulos encontrados" in summary


def test_finished_run_shows_final_cpm(outputs, tmp_path):
    write_study(tmp_path / "datos")
    write_detector_run(outputs, tmp_path / "datos", finished=True)
    at = run_app("app_pages/detector.py")
    cpm = next(m for m in at.metric if m.label == "CPM")
    assert cpm.value == "0.800"
    assert "0.700 a 0.900" in cpm.help
    assert any(c.value == "Corrida terminada." for c in at.caption)


def test_missing_study_shows_error(outputs, tmp_path):
    (tmp_path / "sin_datos").mkdir()
    write_detector_run(outputs, tmp_path / "sin_datos", finished=False)
    at = run_app("app_pages/detector.py")
    assert at.error and at.error[0].value.startswith("No encuentro")


def test_without_a_data_folder_the_viewer_says_so(outputs, tmp_path):
    write_detector_run(outputs, tmp_path / "no_existe", finished=False)
    at = run_app("app_pages/detector.py")
    assert not at.error
    assert any("DEEPLUNG_DATOS" in w.value for w in at.warning)


def test_a_run_made_in_docker_uses_the_data_folder_of_this_computer(outputs, tmp_path):
    """Una corrida del contenedor guarda /datos: el visor usa la carpeta de otra corrida."""
    write_study(tmp_path / "datos")
    write_detector_run(outputs, tmp_path / "datos", finished=True)
    docker = outputs / "detector/zz_docker"  # la última en la lista, como docker_prueba
    docker.mkdir()
    for name in ("done.txt", "times.csv", "detections.csv"):
        (docker / name).write_bytes((outputs / "detector/prueba" / name).read_bytes())
    (docker / "config.json").write_text(json.dumps({"fold": 0, "series": 1, "root": "/datos"}))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.switch_page("app_pages/detector.py").run()
    at.selectbox(key="detector_run").set_value("zz_docker").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.image) == 2  # corte completo y acercamiento


def test_training_page(outputs):
    write_training_run(outputs)
    at = run_app("app_pages/entrenamiento.py")
    shown = metrics(at)
    assert shown["Fold"] == "terminado"
    assert shown["AUC"] == "0.910"
    assert shown["Exactitud"] == "85.0%"
    assert len(at.echarts_chart) == 2
    table = at.dataframe[-1].value
    assert table.loc[0, "corrida"] == "clasificador"
    assert table.loc[0, "AUC LNDb"] == pytest.approx(0.8)


def test_analyze_page_with_local_path(outputs, tmp_path, monkeypatch):
    """La página de análisis lee el estudio, corre el detector (simulado) y lo muestra."""
    from deeplung import analysis

    write_study(tmp_path / "datos")
    found = pd.DataFrame(
        [[32.0, 32.0, 20.0, 6.0, 6.0, 6.0, 0.95], [10.0, 50.0, 20.0, 5.0, 5.0, 5.0, 0.3]],
        columns=analysis.COLUMNS,
    )
    calls = []

    def fake_detection(volume):
        calls.append(volume.array.shape)
        return found, 12.0

    monkeypatch.setattr(analysis, "run_detection", fake_detection)
    at = run_app("app_pages/analizar.py")
    assert "No es un dispositivo médico" in at.warning[0].value
    assert not at.button  # sin estudio no hay nada que analizar

    at.text_input(key="analyze_path").set_value(str(tmp_path / f"datos/LUNA/Data/{UID}.mhd")).run()
    at.button(key="analyze_go").click().run()
    finish_analysis(at)
    assert calls == [(40, 64, 64)]
    assert metrics(at)["Detecciones mostradas"] == "1 de 2"  # umbral 0,5
    assert len(at.image) == 2

    at.slider(key="analyze_threshold").set_value(0.2).run()
    assert metrics(at)["Detecciones mostradas"] == "2 de 2"
    at.toggle(key="analyze_corrected").set_value(False).run()
    assert at.dataframe[0].value["x (mm)"].tolist() == [32.0, 10.0]
    assert len(calls) == 1  # cambiar controles no vuelve a correr el detector

    at.button(key="analyze_new").click().run()  # empezar con otro estudio
    assert not at.exception, at.exception
    assert at.text_input(key="analyze_path").value == ""
    assert "analysis_job" not in at.session_state  # libera el volumen anterior
    assert at.session_state["analyze_round"] == 1  # los cargadores quedan vacíos
    assert not at.metric and not at.button


def test_analyze_page_rejects_a_wrong_path(outputs, tmp_path):
    at = run_app("app_pages/analizar.py")
    at.text_input(key="analyze_path").set_value(str(tmp_path / "no_existe.mhd")).run()
    at.button(key="analyze_go").click().run()
    finish_analysis(at)
    assert "No existe" in at.error[0].value


def test_slice_buttons_and_playback(outputs, tmp_path):
    write_study(tmp_path / "datos")
    write_detector_run(outputs, tmp_path / "datos", finished=True)
    at = run_app("app_pages/detector.py")
    nxt = next(b for b in at.button if b.key.endswith("_next"))
    nxt.click().run()
    nxt = next(b for b in at.button if b.key.endswith("_next"))
    nxt.click().run()
    assert "+2.0 mm del centro" in at.image[0].captions[0]
    prev = next(b for b in at.button if b.key.endswith("_prev"))
    prev.click().run()
    assert "+1.0 mm del centro" in at.image[0].captions[0]

    at.button(key="viewer_play_button").click().run()
    assert not at.exception, at.exception
    assert at.button(key="viewer_play_button").label == "Pausa"
    assert next(b for b in at.button if b.key.endswith("_next")).disabled
    shown = at.image[0].captions[0]
    at.run()  # cada vuelta del temporizador avanza un corte
    assert at.image[0].captions[0] != shown
    at.button(key="viewer_play_button").click().run()
    assert at.button(key="viewer_play_button").label == "Reproducir"


def test_analyze_page_with_a_dicom_folder(outputs, tmp_path, monkeypatch):
    pytest.importorskip("pydicom")
    from test_dicom import series_files

    from deeplung import analysis

    monkeypatch.delenv("DEEPLUNG_SITE", raising=False)
    found = pd.DataFrame([[-20.0, 35.0, -100.0, 6.0, 6.0, 6.0, 0.9]], columns=analysis.COLUMNS)
    monkeypatch.setattr(analysis, "run_detection", lambda volume: (found, 5.0))
    for name, patient in (("anonimo", None), ("con_nombre", "Perez^Juan")):
        folder = tmp_path / name
        folder.mkdir()
        for f in series_files(patient=patient):
            (folder / f.name).write_bytes(f.getvalue())

    at = run_app("app_pages/analizar.py")
    at.text_input(key="analyze_path").set_value(str(tmp_path / "anonimo")).run()
    assert "Tórax · 20 cortes" in at.selectbox[0].options[0]
    at.button(key="analyze_go").click().run()
    finish_analysis(at)
    assert metrics(at)["Detecciones mostradas"] == "1 de 1"
    assert len(at.image) == 2

    at.text_input(key="analyze_path").set_value(str(tmp_path / "con_nombre")).run()
    assert "PatientName" in at.error[0].value and "Perez" not in at.error[0].value
    assert not any(b.key == "analyze_go" for b in at.button)


def test_analysis_keeps_running_when_switching_pages(outputs, tmp_path, monkeypatch):
    """Cambiar de pestaña no detiene el análisis: sigue en un hilo y el resultado espera."""
    import threading

    from deeplung import analysis

    write_study(tmp_path / "datos")
    found = pd.DataFrame([[32.0, 32.0, 20.0, 6.0, 6.0, 6.0, 0.95]], columns=analysis.COLUMNS)
    release, calls = threading.Event(), []

    def slow_detection(volume):
        calls.append(volume.array.shape)
        assert release.wait(30)
        return found, 90.0

    monkeypatch.setattr(analysis, "run_detection", slow_detection)
    at = run_app("app_pages/analizar.py")
    at.text_input(key="analyze_path").set_value(str(tmp_path / f"datos/LUNA/Data/{UID}.mhd")).run()
    at.button(key="analyze_go").click().run()
    assert not at.exception, at.exception
    assert not at.metric  # todavía analizando

    at.switch_page("app_pages/detector.py").run()  # otra pestaña mientras analiza
    assert not at.exception, at.exception
    assert any("en segundo plano" in info.value for info in at.info)
    release.set()
    assert at.session_state["analysis_job"].wait(30)
    at.run()
    assert any("Terminó el análisis" in done.value for done in at.success)

    at.switch_page("app_pages/analizar.py").run()
    assert not at.exception, at.exception
    assert at.text_input(key="analyze_path").value.endswith(".mhd")  # la ruta se conserva
    assert metrics(at)["Detecciones mostradas"] == "1 de 1"
    assert calls == [(40, 64, 64)]  # una sola vez, sin repetir el análisis
    at.switch_page("app_pages/detector.py").run()
    assert not any("Terminó el análisis" in done.value for done in at.success)  # ya se vio


def test_go_to_options_with_the_same_text_can_all_be_picked(outputs, tmp_path):
    """Dos marcas con el mismo texto no deben confundirse en «Ir a»."""
    write_study(tmp_path / "datos")
    write_detector_run(outputs, tmp_path / "datos", finished=True)
    csv = outputs / "detector/prueba/detections.csv"
    csv.write_text(csv.read_text() + f"{UID},50,10,20,5,5,5,0.7\n")  # mismo puntaje que otra
    at = run_app("app_pages/detector.py")
    options = at.pills[0].options
    assert len(set(options)) == len(options) == 4
    at.pills[0].set_value(2).run()
    assert at.pills[0].value == 2


def test_node_page_without_a_node_says_how_to_start_it(outputs):
    at = run_app("app_pages/nodo.py")
    assert "Todavía no hay un nodo" in at.info[0].title


def test_node_page_shows_a_running_node(outputs):
    write_node(outputs, alive=True)
    at = run_app("app_pages/nodo.py")
    assert "DEEPLUNG" in at.success[0].value and "activo" in at.success[0].value
    shown = metrics(at)
    assert shown["Series analizadas"] == "1" and shown["Con error"] == "1"
    assert shown["Cortes rechazados"] == "40"
    assert any("Analizando la serie **s3**" in info.value for info in at.info)
    reception, reasons, results, detail = (d.value for d in at.dataframe)
    assert reception["serie"].tolist() == ["abc123"]
    assert reasons["cortes"].tolist() == [40]
    assert results["seudonimo"].tolist() == ["s1", "s2"]  # lo más reciente primero
    assert detail["puntaje"].tolist() == [0.9, 0.2]  # detalle del más reciente
    assert any("LightSpeed" in c.value for c in at.caption)


def test_node_page_shows_what_a_stopped_node_left_on_disk(outputs):
    write_node(outputs, alive=False)
    at = run_app("app_pages/nodo.py")
    assert "versión anterior del nodo" in at.info[0].value
    assert metrics(at)["Cortes rechazados"] == "-"
    reception = at.dataframe[0].value
    assert reception.values.tolist() == [["abc123", 3]]
    assert any("al volver a arrancar el nodo" in c.value for c in at.caption)


def test_first_tab_is_analyze(outputs):
    at = run_app()
    assert "No es un dispositivo médico" in at.warning[0].value


def test_lndb_run_uses_lndb_annotations_and_images(outputs, tmp_path):
    """Una corrida de LNDb se evalúa con las anotaciones de LNDb y abre sus imágenes."""
    import math

    root = tmp_path / "datos"
    write_study(root)
    (root / "LNDB/Data").mkdir(parents=True)
    for ext in ("mhd", "raw"):
        source = (root / f"LUNA/Data/{UID}.{ext}").read_bytes()
        if ext == "mhd":
            source = source.replace(UID.encode(), b"LNDb-0001")
        (root / f"LNDB/Data/LNDb-0001.{ext}").write_bytes(source)
    (root / "LNDB/trainset_csv").mkdir(parents=True)
    volume = math.pi / 6 * 6**3
    (root / "LNDB/trainset_csv/trainNodules_gt.csv").write_text(
        "LNDbID,RadID,RadFindingID,FindingID,x,y,z,AgrLevel,Nodule,Volume,Text\n"
        f"1,1,1,1,32,32,20,1,1,{volume},5\n"
    )
    run = outputs / "detector/lndb"
    run.mkdir(parents=True)
    config = {"dataset": "lndb", "roi": [192, 192, 80], "series": 1, "root": str(root)}
    (run / "config.json").write_text(json.dumps(config))
    (run / "done.txt").write_text("LNDb-0001\n")
    (run / "detections.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,sizeX,sizeY,sizeZ,probability\nLNDb-0001,32.5,32,20,6,6,6,0.9\n"
    )
    at = run_app("app_pages/detector.py")
    assert metrics(at)["Nódulos encontrados"] == "1 de 1"
    assert len(at.image) == 2
