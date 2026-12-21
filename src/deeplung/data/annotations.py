"""Anotaciones de LUNA16 y LNDb en un formato común."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Finding:
    dataset: str
    patient_id: str
    series_id: str
    x: float
    y: float
    z: float
    diameter_mm: float | None  # None si no se midió
    is_nodule: bool
    agreement: int | None = None  # radiólogos que coinciden (solo LNDb)

    @property
    def xyz(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


def _rows(path: str | Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def load_luna(
    annotations_csv, candidates_csv=None, n_negatives: int = 0, seed: int = 0
) -> list[Finding]:
    """Nódulos de LUNA16 y, si se pide, una muestra de candidatos negativos.

    LUNA16 identifica series, no pacientes. Se usa el UID de la serie como paciente; si
    alguien tuviera dos series, este CSV no permite saberlo.
    """

    def finding(row, diameter, is_nodule):
        series = row["seriesuid"]
        xyz = (float(row[k]) for k in ("coordX", "coordY", "coordZ"))
        return Finding("luna16", series, series, *xyz, diameter, is_nodule)

    findings = [finding(r, float(r["diameter_mm"]), True) for r in _rows(annotations_csv)]
    if n_negatives:
        if candidates_csv is None:
            raise ValueError("Para muestrear negativos hace falta candidates_csv")
        negatives = [r for r in _rows(candidates_csv) if r["class"] == "0"]
        sample = random.Random(seed).sample(negatives, n_negatives)
        findings += [finding(r, None, False) for r in sample]
    return findings


def load_lndb(nodules_gt_csv) -> list[Finding]:
    """Hallazgos de LNDb a partir de trainNodules_gt.csv."""
    findings = []
    for r in _rows(nodules_gt_csv):
        case = f"LNDb-{int(float(r['LNDbID'])):04d}"
        xyz = (float(r[k]) for k in "xyz")
        is_nodule = int(r["Nodule"]) == 1
        # En los no nódulos el volumen es un valor de relleno (3 mm), no una medida.
        diameter = 2 * (3 * float(r["Volume"]) / (4 * math.pi)) ** (1 / 3) if is_nodule else None
        findings.append(
            Finding("lndb", case, case, *xyz, diameter, is_nodule, int(r["AgrLevel"]))
        )
    return findings
