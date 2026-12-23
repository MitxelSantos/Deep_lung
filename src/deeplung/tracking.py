"""Registro de corridas en MLflow a partir de lo que ya queda en ``outputs/``.

El entrenamiento y el detector escriben ``config.json``, ``metrics.json`` y, en el
entrenamiento, un ``history.csv`` por fold. Aquí se leen esas carpetas y se registran como
corridas de MLflow, así que sirve igual para corridas nuevas y para las de antes.

- Es opcional: sin MLflow instalado, o con ``DEEPLUNG_MLFLOW=0``, no hace nada.
- Por defecto guarda todo en ``outputs/mlflow/`` (SQLite y artefactos), fuera de git. Con
  ``MLFLOW_TRACKING_URI`` se puede apuntar a otro servidor, por ejemplo en una GPU alquilada.
- La telemetría de MLflow queda apagada: nada sale del equipo.
- Registrar dos veces la misma carpeta reemplaza la corrida anterior, no la duplica.

Interfaz local (PowerShell, en la carpeta del proyecto):
    .venv\\Scripts\\mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "outputs/mlflow"
TRAINING, DETECTOR = "clasificacion-cubos", "detector-luna16"
DETECTOR_TRAINING = "detector-entrenamiento"


def _mlflow():
    if os.environ.get("DEEPLUNG_MLFLOW") == "0":
        return None
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError:
        return None
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        STORE.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(STORE / 'mlflow.db').as_posix()}")
    return mlflow


def _experiment(mlflow, name: str) -> str:
    found = mlflow.get_experiment_by_name(name)
    if found is not None:
        return found.experiment_id
    uri = mlflow.get_tracking_uri()
    location = None
    if uri.startswith("sqlite:///"):
        # Los artefactos van junto a la base, no en la carpeta desde donde se corre
        location = (Path(uri.removeprefix("sqlite:///")).parent / "artifacts" / name).as_uri()
    return mlflow.create_experiment(name, artifact_location=location)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() or None
    except OSError:
        return None


def _flat(prefix: str, value, out: dict) -> dict:
    """Aplana dicts anidados en claves con «/»; las listas quedan como texto."""
    if isinstance(value, dict):
        for k, v in value.items():
            _flat(f"{prefix}/{k}" if prefix else str(k), v, out)
    elif value is not None:
        out[prefix] = value if isinstance(value, int | float | str | bool) else json.dumps(value)
    return out


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _log(experiment: str, folder: Path, params: dict, metrics: dict, steps=(), artifacts=()):
    mlflow = _mlflow()
    if mlflow is None:
        return None
    from mlflow.entities import Metric

    experiment_id = _experiment(mlflow, experiment)
    source = (
        folder.resolve().relative_to(ROOT).as_posix()
        if folder.resolve().is_relative_to(ROOT)
        else str(folder.resolve())
    )
    for old in mlflow.search_runs(
        [experiment_id], filter_string=f"tags.carpeta = '{source}'", output_format="list"
    ):
        mlflow.delete_run(old.info.run_id)
    tags = {"carpeta": source, "commit": _git_commit() or "desconocido"}
    with mlflow.start_run(experiment_id=experiment_id, run_name=folder.name, tags=tags) as run:
        mlflow.log_params({k: str(v)[:6000] for k, v in params.items()})
        numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}
        mlflow.log_metrics(numeric)
        if steps:
            client = mlflow.tracking.MlflowClient()
            batch = [Metric(key, float(v), 0, int(step)) for key, v, step in steps]
            for i in range(0, len(batch), 1000):
                client.log_batch(run.info.run_id, metrics=batch[i : i + 1000])
        for path in artifacts:
            if path.exists():
                mlflow.log_artifact(str(path))
        return run.info.run_id


def log_training_run(folder: str | Path) -> str | None:
    """Registra una corrida de ``deeplung.train`` (carpeta con config.json y metrics.json)."""
    folder = Path(folder)
    config = _read(folder / "config.json")
    params = _flat("", config, {})
    metrics = _flat("", _read(folder / "metrics.json"), {})
    for key in [k for k in metrics if k.endswith("auc_ci95")]:
        low, high = json.loads(metrics.pop(key))
        metrics[f"{key}/bajo"], metrics[f"{key}/alto"] = low, high
    if "fold_auc" in metrics:
        for i, auc in enumerate(json.loads(metrics.pop("fold_auc"))):
            metrics[f"fold{i}/auc_prueba"] = auc
    steps = []
    for history_file in sorted(folder.glob("fold*/history.csv")):
        fold = history_file.parent.name
        history = pd.read_csv(history_file)
        for column in ("train_loss", "val_loss", "val_auc", "lr"):
            pairs = zip(history["epoch"], history[column], strict=True)
            steps += [(f"{fold}/{column}", v, e) for e, v in pairs]
    artifacts = [folder / "config.json", folder / "metrics.json"]
    return _log(TRAINING, folder, params, metrics, steps, artifacts)


def log_detector_run(folder: str | Path) -> str | None:
    """Registra una corrida de ``scripts/evaluar_detector.py``."""
    folder = Path(folder)
    config = _read(folder / "config.json")
    params = {k: v for k, v in _flat("", config, {}).items() if k != "root"}
    metrics = {}
    for group, values in _read(folder / "metrics.json").items():
        if not isinstance(values, dict):
            continue
        for key in ("scans", "nodules", "detected_any_score", "cpm"):
            if key in values:
                metrics[f"{group}/{key}"] = values[key]
        if "cpm_ci95" in values:
            metrics[f"{group}/cpm_ci95/bajo"], metrics[f"{group}/cpm_ci95/alto"] = values[
                "cpm_ci95"
            ]
        for rate, sens in values.get("froc", {}).items():
            metrics[f"{group}/sensibilidad_fp_{rate}"] = sens
    artifacts = [
        folder / name
        for name in ("config.json", "metrics.json", "nodulos_analisis.json", "perdidos.png")
    ]
    return _log(DETECTOR, folder, params, metrics, (), artifacts)


def log_detector_training(folder: str | Path) -> str | None:
    """Registra un entrenamiento de ``deeplung.detection.entrenar``."""
    folder = Path(folder)
    params = _flat("", _read(folder / "config.json"), {})
    result = _read(folder / "metrics.json")
    metrics = {}
    best = result.get("mejor", {})
    for key in ("cpm", "epoca", "estudios", "nodulos"):
        if isinstance(best.get(key), int | float):
            metrics[f"mejor/{key}"] = best[key]
    for rate, sens in best.get("froc", {}).items():
        metrics[f"mejor/sensibilidad_fp_{rate}"] = sens
    for key, value in result.get("estudios", {}).items():
        metrics[f"estudios/{key}"] = value
    if "peak_gpu_mb" in result:
        metrics["peak_gpu_mb"] = result["peak_gpu_mb"]
    steps = []
    history_file = folder / "history.csv"
    if history_file.exists():
        history = pd.read_csv(history_file)
        for column in ("train_loss", "loss_cls", "loss_box", "lr", "val_cpm"):
            if column in history:
                for e, v in zip(history["epoch"], history[column], strict=True):
                    if pd.notna(v):
                        steps.append((column, v, e))
    artifacts = [folder / n for n in ("config.json", "metrics.json", "particion.json")]
    return _log(DETECTOR_TRAINING, folder, params, metrics, steps, artifacts)
