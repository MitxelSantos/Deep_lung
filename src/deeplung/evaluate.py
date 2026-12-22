"""Métricas de detección (FROC, CPM) y de clasificación.

La clase positiva es siempre «nódulo».
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

CPM_FP_RATES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


@dataclass(frozen=True)
class ScanResult:
    """Detecciones de un estudio ya emparejadas con sus nódulos."""

    n_nodules: int
    tp_scores: np.ndarray  # mejor puntaje de cada nódulo detectado
    fp_scores: np.ndarray


LUNA16_MAX_DETECTIONS = 100  # el script oficial descarta el resto de cada estudio
LUNA16_DEFAULT_DIAMETER = 10.0  # para hallazgos ignorados sin diámetro (valor -1)


def match_scan(
    det_xyz,
    det_scores,
    nodule_xyz,
    nodule_diameters,
    ignore_xyz=(),
    ignore_diameters=(),
    max_detections: int | None = LUNA16_MAX_DETECTIONS,
) -> ScanResult:
    """Empareja con la regla de LUNA16: acierto si la distancia es menor que el radio.

    Varias detecciones sobre un nódulo cuentan como una. Las que caen en hallazgos
    ignorados no suman ni restan. Como el script oficial, si hay más de ``max_detections``
    se conservan las que superan el puntaje de la siguiente (los empates en el límite se
    descartan). Un diámetro negativo vale 10 mm.
    """
    det = np.asarray(det_xyz, dtype=float).reshape(-1, 3)
    scores = np.asarray(det_scores, dtype=float).reshape(-1)
    if len(det) != len(scores):
        raise ValueError("Debe haber un puntaje por detección")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Hay puntajes no finitos")
    if max_detections is not None and len(scores) > max_detections:
        keep = scores > np.sort(scores)[::-1][max_detections]
        det, scores = det[keep], scores[keep]

    def hits(centers, diameters) -> np.ndarray:
        c = np.asarray(centers, dtype=float).reshape(-1, 3)
        d = np.asarray(diameters, dtype=float).reshape(-1)
        if len(c) != len(d):
            raise ValueError("Debe haber un diámetro por hallazgo")
        r2 = (np.where(d < 0, LUNA16_DEFAULT_DIAMETER, d) / 2) ** 2
        return ((det[:, None] - c[None]) ** 2).sum(axis=-1) < r2[None]

    on_nodule = hits(nodule_xyz, nodule_diameters)
    on_ignored = hits(ignore_xyz, ignore_diameters).any(axis=1)
    tp = [scores[column].max() for column in on_nodule.T if column.any()]
    fp = scores[~on_nodule.any(axis=1) & ~on_ignored]
    return ScanResult(on_nodule.shape[1], np.array(tp, dtype=float), fp)


def froc(scans: Sequence[ScanResult], fp_rates: Sequence[float] = CPM_FP_RATES) -> np.ndarray:
    """Sensibilidad en cada tasa de falsos positivos por estudio.

    Hay que incluir todos los estudios, también los que no tienen nódulos ni detecciones.
    """
    n_nodules = sum(s.n_nodules for s in scans)
    if not n_nodules:
        raise ValueError("No hay nódulos para evaluar")
    tp = np.sort(np.concatenate([s.tp_scores for s in scans]))
    fp = np.sort(np.concatenate([s.fp_scores for s in scans]))
    thresholds = np.unique(np.concatenate([tp, fp]))[::-1]
    sens = (len(tp) - np.searchsorted(tp, thresholds, side="left")) / n_nodules
    fps = (len(fp) - np.searchsorted(fp, thresholds, side="left")) / len(scans)
    fps = np.concatenate([[0.0], fps])
    sens = np.concatenate([[0.0], sens])
    # La curva es una escalera: con el mismo número de falsos positivos, la sensibilidad sube
    # en vertical. Como el script oficial (np.interp sobre todos los puntos de roc_curve), en
    # una tasa exacta se toma lo alto del escalón y entre dos tasas se une lo alto del escalón
    # anterior con lo bajo del siguiente. Unir solo los puntos altos adelantaba cada subida.
    last = np.append(np.diff(fps) > 0, True)
    first = np.insert(np.diff(fps) > 0, 0, True)
    x, top, bottom = fps[last], sens[last], sens[first]
    out = []
    for rate in np.asarray(fp_rates, dtype=float):
        k = int(np.searchsorted(x, rate, side="right")) - 1
        if x[k] == rate or k == len(x) - 1:
            out.append(top[k])
        else:
            t = (rate - x[k]) / (x[k + 1] - x[k])
            out.append(top[k] + t * (bottom[k + 1] - top[k]))
    return np.array(out)


def cpm(scans: Sequence[ScanResult]) -> float:
    """Promedio de sensibilidad en las siete tasas de LUNA16."""
    return float(froc(scans).mean())


def cpm_interval(
    scans_by_patient: Mapping[str, Sequence[ScanResult]],
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Intervalo de confianza del CPM, remuestreando pacientes completos."""
    groups = list(scans_by_patient.values())
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sample = [s for i in rng.integers(len(groups), size=len(groups)) for s in groups[i]]
        if any(s.n_nodules for s in sample):
            values.append(cpm(sample))
    if not values:
        raise ValueError("No hay nódulos para evaluar")
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def _both_classes(is_nodule) -> np.ndarray:
    y = np.asarray(is_nodule, dtype=bool)
    if y.all() or not y.any():
        raise ValueError("Se necesitan ejemplos de ambas clases")
    return y


def roc_auc(is_nodule, scores) -> float:
    """AUC con los puntajes continuos; los empates valen medio punto."""
    y = _both_classes(is_nodule)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y], np.sort(s[~y])
    below = np.searchsorted(neg, pos, side="left")
    up_to = np.searchsorted(neg, pos, side="right")
    return float((below + up_to).mean() / 2 / len(neg))


def auc_interval(
    is_nodule, scores, patients, n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Intervalo de confianza del AUC, remuestreando pacientes completos."""
    y, s = np.asarray(is_nodule, dtype=bool), np.asarray(scores, dtype=float)
    _, group = np.unique(np.asarray(patients), return_inverse=True)
    rows = np.split(np.argsort(group, kind="stable"), np.cumsum(np.bincount(group))[:-1])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sample = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        if 0 < y[sample].sum() < len(sample):
            values.append(roc_auc(y[sample], s[sample]))
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def sensitivity_specificity(is_nodule, scores, threshold: float) -> tuple[float, float]:
    y = _both_classes(is_nodule)
    predicted = np.asarray(scores, dtype=float) >= threshold
    return float(predicted[y].mean()), float((~predicted[~y]).mean())
