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
