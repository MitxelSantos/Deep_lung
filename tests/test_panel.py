import json

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("PIL")

from deeplung import panel  # noqa: E402
from deeplung.data.volume import Volume  # noqa: E402


def write_history(folder, epochs):
    folder.mkdir(parents=True)
    rows = ["epoch,train_loss,val_loss,val_auc,lr,seconds"]
    rows += [f"{e},0.5,0.6,0.8,0.001,1.0" for e in range(1, epochs + 1)]
    (folder / "history.csv").write_text("\n".join(rows) + "\n")


def test_running_training_reports_current_fold(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"n_folds": 5, "max_epochs": 10}))
    write_history(run / "fold0", 10)
    write_history(run / "fold1", 3)
    loaded = panel.load_run("r", tmp_path)
    assert loaded.finished_folds == [0]
    assert loaded.current_fold == 1
    assert loaded.metrics is None
    table = panel.runs_table(tmp_path)
    assert table.loc[0, "estado"] == "fold 2 de 5"


def test_detector_eta_uses_recent_study_times(tmp_path):
    run = tmp_path / "d"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"series": 10}))
    (run / "done.txt").write_text("a\nb\n")
    (run / "times.csv").write_text("a,100\nb,120\n")
    (run / "detections.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,sizeX,sizeY,sizeZ,probability\na,0,0,0,5,5,5,0.9\n"
    )
    loaded = panel.load_detector_run("d", tmp_path)
    assert loaded.total == 10
    assert loaded.eta_seconds() == pytest.approx(110 * 8)
    nodules = {"a": ([[0.0, 0.0, 0.0]], [6.0])}
    table, results = panel.scan_table(loaded, nodules, {})
    assert table["encontrados"].tolist() == [1, 0]
    assert panel.froc_table(results)["sensibilidad"].iloc[-1] == 1.0


def test_size_table_counts_nodules_by_diameter(tmp_path):
    run = tmp_path / "d"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"series": 2}))
    (run / "done.txt").write_text("a\nb\n")
    (run / "detections.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,probability\na,0,0,0,0.9\na,50,0,0,0.3\n"
    )
    nodules = {
        "a": ([[0.0, 0.0, 0.0], [51.0, 0.0, 0.0], [90.0, 0.0, 0.0]], [5.0, 8.0, 12.0]),
        "c": ([[0.0, 0.0, 0.0]], [4.0]),  # estudio sin terminar: no cuenta
    }
    table = panel.size_table(panel.load_detector_run("d", tmp_path), nodules).set_index("diámetro")
    assert table.loc["3 a 6 mm", "encontrados"] == 1
    assert table.loc["6 a 10 mm", "encontrados"] == 1
    assert table.loc["6 a 10 mm", "puntaje > 0.5"] == 0  # la detección cercana tiene 0,3
    assert table.loc["10 a 20 mm", "sensibilidad"] == 0
    assert table["nódulos"].sum() == 3


def test_viewer_marks_classify_with_luna16_rule():
    import pandas as pd

    det = pd.DataFrame(
        {
            "coordX": [0.0, 30.0, 60.0],
            "coordY": [0.0, 0.0, 0.0],
            "coordZ": [0.0, 0.0, 0.0],
            "probability": [0.9, 0.8, 0.7],
        }
    )
    nodules = ([[1.0, 0.0, 0.0], [100.0, 0.0, 0.0]], [6.0, 8.0])
    ignored = ([[31.0, 0.0, 0.0]], [-1.0])  # sin diámetro: vale 10 mm
    marks = panel.viewer_marks(det, nodules, ignored)
    status = [(m["kind"], m["status"]) for m in marks]
    assert status == [
        ("nódulo", "encontrado"),
        ("nódulo", "perdido"),
        ("ignorado", "ignorado"),
        ("detección", "acierto"),
        ("detección", "ignorado"),
        ("detección", "falso positivo"),
    ]
    assert all(m.get("shape") == "square" for m in marks if m["kind"] == "detección")
    # un ignorado encima de un nódulo anotado no se dibuja dos veces
    repeated = ([[31.0, 0.0, 0.0], [1.5, 0.0, 0.0]], [-1.0, 5.0])
    kinds = [m["kind"] for m in panel.viewer_marks(det, nodules, repeated)]
    assert kinds.count("ignorado") == 1


def test_render_slice_window_and_offset():
    array = np.full((20, 64, 64), -1000, dtype=np.int16)
    array[15] = 0  # un corte con agua, a 10 mm del centro
    volume = Volume(array, np.zeros(3), np.array([1.0, 1.0, 2.0]), np.eye(3))
    center = [32.0, 32.0, 20.0]
    lung = np.asarray(panel.render_slice(volume, center, [], dz_mm=10.0))
    soft = np.asarray(panel.render_slice(volume, center, [], dz_mm=10.0, window=(-160, 240)))
    assert lung[0, 0, 0] == int(1000 / 1400 * 255)  # 0 HU en la ventana de pulmón
    assert soft[0, 0, 0] == int(160 / 400 * 255)  # y en la de mediastino
    assert np.asarray(panel.render_slice(volume, center, []))[0, 0, 0] == 0  # aire en el centro


def test_render_slice_marks_only_visible_planes():
    array = np.full((20, 64, 64), -1000, dtype=np.int16)
    volume = Volume(array, np.zeros(3), np.array([1.0, 1.0, 2.0]), np.eye(3))
    near = {"xyz": [32.0, 32.0, 20.0], "diameter": 8.0, "color": "#ff0000", "text": "a"}
    far = {"xyz": [10.0, 10.0, 36.0], "diameter": 4.0, "color": "#00ff00", "text": "b"}
    image = np.asarray(panel.render_slice(volume, [32.0, 32.0, 20.0], [near, far]))
    assert (image[..., 0] > 200).any()  # el círculo rojo está en el corte
    assert not ((image[..., 1] > 200) & (image[..., 0] < 50)).any()  # el verde no
    zoom = panel.render_slice(volume, [32.0, 32.0, 20.0], [near], half_mm=10, scale=3)
    assert zoom.size == (60, 60)


def test_data_root_prefers_the_variable_then_the_run_then_other_runs(tmp_path, monkeypatch):
    here, there = tmp_path / "datos", tmp_path / "otros"
    here.mkdir()
    there.mkdir()
    runs = tmp_path / "detector"
    (runs / "vieja").mkdir(parents=True)
    (runs / "vieja/config.json").write_text(json.dumps({"root": str(there)}))
    monkeypatch.delenv("DEEPLUNG_DATOS", raising=False)

    assert panel.data_root({"root": str(here)}, runs) == str(here)
    # hecha en el contenedor: /datos no existe aquí, se usa la de otra corrida
    assert panel.data_root({"root": "/datos_que_no_existen"}, runs) == str(there)
    monkeypatch.setenv("DEEPLUNG_DATOS", str(here))
    assert panel.data_root({"root": str(there)}, runs) == str(here)
    monkeypatch.setenv("DEEPLUNG_DATOS", str(tmp_path / "tampoco"))
    assert panel.data_root({}, tmp_path / "vacia") is None
