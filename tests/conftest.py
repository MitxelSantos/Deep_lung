import pytest


@pytest.fixture(autouse=True)
def no_mlflow(monkeypatch):
    """Las pruebas no registran nada en el MLflow real de outputs/ (test_tracking lo reactiva)."""
    monkeypatch.setenv("DEEPLUNG_MLFLOW", "0")
