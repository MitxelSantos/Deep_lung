"""Particiones por paciente. Nunca por cubo."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path


def patient_folds(
    nodules_per_patient: Mapping[str, int], n_folds: int, seed: int = 0
) -> dict[str, int]:
    """Asigna cada paciente a un fold, equilibrando nódulos y luego pacientes.

    Incluye también a los pacientes con cero nódulos. El resultado no depende del orden.
    """
    if not 2 <= n_folds <= len(nodules_per_patient):
        raise ValueError("n_folds debe estar entre 2 y el número de pacientes")

    def order(patient: str):
        digest = hashlib.sha256(f"{seed}:{patient}".encode()).hexdigest()
        return (-nodules_per_patient[patient], digest)

    nodules, patients = [0] * n_folds, [0] * n_folds
    folds = {}
    for patient in sorted(nodules_per_patient, key=order):
        count = nodules_per_patient[patient]
        if count:
            fold = min(range(n_folds), key=lambda k: (nodules[k], patients[k], k))
        else:
            fold = min(range(n_folds), key=lambda k: (patients[k], k))
        folds[patient] = fold
        nodules[fold] += count
        patients[fold] += 1
    return folds


def load_lndb_folds(train_folds_csv: str | Path) -> dict[str, int]:
    """Lee los cuatro folds oficiales de LNDb."""
    folds: dict[str, int] = {}
    with open(train_folds_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for column, value in row.items():
                if value:
                    case = f"LNDb-{int(value):04d}"
                    if case in folds:
                        raise ValueError(f"{case} aparece en más de un fold")
                    folds[case] = int(column.removeprefix("Fold"))
    return folds


def assert_disjoint(**groups: Iterable[str]) -> None:
    """Falla si un paciente está en más de un grupo (train, val, test...)."""
    counts = Counter(p for patients in groups.values() for p in set(patients))
    repeated = sum(n > 1 for n in counts.values())
    if repeated:
        # Sin identificadores: el mensaje puede terminar en un registro.
        raise ValueError(f"Fuga de datos: {repeated} pacientes en más de un grupo")
