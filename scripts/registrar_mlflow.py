"""Registra en MLflow las corridas de outputs/: clasificadores, detector y detector propio.

Se puede repetir: cada carpeta reemplaza su registro anterior.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\registrar_mlflow.py
    # Ver las corridas en http://127.0.0.1:5000
    .venv\\Scripts\\mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
"""

import argparse
from pathlib import Path

from deeplung.tracking import log_detector_run, log_detector_training, log_training_run

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
OFF = "sin MLflow (no está instalado o DEEPLUNG_MLFLOW=0)"


def main():
    for folder in sorted((OUTPUTS / "runs").glob("*/metrics.json")):
        run_id = log_training_run(folder.parent)
        print(f"entrenamiento  {folder.parent.name:30} {run_id or OFF}")
    for folder in sorted((OUTPUTS / "detector").glob("*/metrics.json")):
        run_id = log_detector_run(folder.parent)
        print(f"detector       {folder.parent.name:30} {run_id or OFF}")
    for folder in sorted((OUTPUTS / "detector_entrenado").glob("*/metrics.json")):
        run_id = log_detector_training(folder.parent)
        print(f"detector propio {folder.parent.name:29} {run_id or OFF}")


if __name__ == "__main__":
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    main()
