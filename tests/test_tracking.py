import json

import pytest

from deeplung import tracking


def make_training_run(folder):
    (folder / "fold0").mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model": "resnet29", "size": 24}))
    (folder / "metrics.json").write_text(
        json.dumps(
            {"all": {"auc": 0.9, "auc_ci95": [0.85, 0.95]}, "fold_auc": [0.9], "by_dataset": {}}
        )
    )
    (folder / "fold0/history.csv").write_text(
        "epoch,train_loss,val_loss,val_auc,lr,seconds\n1,0.7,0.6,0.8,0.001,1\n2,0.5,0.5,0.85,0.001,1\n"
    )


def test_disabled_does_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPLUNG_MLFLOW", "0")
    make_training_run(tmp_path / "r")
    assert tracking.log_training_run(tmp_path / "r") is None


def test_training_run_is_logged_once(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    db = tmp_path / "store/mlflow.db"
    db.parent.mkdir()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db.as_posix()}")
    monkeypatch.delenv("DEEPLUNG_MLFLOW", raising=False)
    make_training_run(tmp_path / "r")

    first = tracking.log_training_run(tmp_path / "r")
    second = tracking.log_training_run(tmp_path / "r")  # reemplaza, no duplica
    experiment = mlflow.get_experiment_by_name(tracking.TRAINING)
    runs = mlflow.search_runs([experiment.experiment_id], output_format="list")
    assert [r.info.run_id for r in runs] == [second] and first != second
    data = runs[0].data
    assert data.metrics["all/auc"] == 0.9
    assert data.metrics["all/auc_ci95/bajo"] == 0.85
    assert data.metrics["fold0/auc_prueba"] == 0.9
    assert data.params["size"] == "24"
    history = mlflow.tracking.MlflowClient().get_metric_history(second, "fold0/val_auc")
    assert [(m.step, m.value) for m in history] == [(1, 0.8), (2, 0.85)]
    # Los artefactos quedan junto a la base de prueba, no en outputs/ del proyecto
    assert (tmp_path / "store/artifacts").exists()


def test_detector_training_is_logged_with_its_curve(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    db = tmp_path / "store/mlflow.db"
    db.parent.mkdir()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db.as_posix()}")
    monkeypatch.delenv("DEEPLUNG_MLFLOW", raising=False)
    run = tmp_path / "retinanet"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"red": "resnet50", "recorte": [192, 192, 80]}))
    best = {"cpm": 0.8, "epoca": 2, "estudios": 3, "nodulos": 4, "froc": {"0.125": 0.5}}
    (run / "metrics.json").write_text(
        json.dumps({"mejor": best, "estudios": {"entrenamiento": 5}, "epocas": 3})
    )
    (run / "history.csv").write_text(
        "epoch,train_loss,loss_cls,loss_box,lr,seconds,val_cpm\n"
        "1,2.0,1.5,0.5,0.01,10,\n2,1.5,1.0,0.5,0.01,10,0.8\n3,1.2,0.8,0.4,0.01,10,\n"
    )
    run_id = tracking.log_detector_training(run)
    data = mlflow.get_run(run_id).data
    assert data.metrics["mejor/cpm"] == 0.8
    assert data.metrics["estudios/entrenamiento"] == 5
    assert data.params["red"] == "resnet50"
    history = mlflow.tracking.MlflowClient().get_metric_history(run_id, "val_cpm")
    assert [(m.step, m.value) for m in history] == [(2, 0.8)]  # solo las épocas validadas
