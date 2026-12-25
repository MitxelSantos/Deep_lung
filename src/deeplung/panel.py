"""Lectura de resultados para el panel en vivo (sin depender de Streamlit).

Todo se lee de ``outputs/``: el entrenamiento y el detector escriben ahí mientras corren, y el
panel solo mira. Nada de esto sale del equipo.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from deeplung.data.volume import Volume
from deeplung.evaluate import CPM_FP_RATES, froc, match_scan

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/runs"
DETECTOR = ROOT / "outputs/detector"
OUTPUTS = ROOT / "outputs"  # el nodo de investigación escribe en outputs/nodo*
ANNOTATIONS = ROOT / "data/external/luna16/evaluation/evaluationScript/annotations"


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None  # todavía no existe o se está escribiendo


# Entrenamiento


@dataclass
class TrainingRun:
    name: str
    config: dict
    histories: dict[int, pd.DataFrame]
    finished_folds: list[int]
    metrics: dict | None

    @property
    def n_folds(self) -> int:
        return int(self.config.get("n_folds", 5))

    @property
    def current_fold(self) -> int | None:
        running = [k for k in self.histories if k not in self.finished_folds]
        return running[0] if running else None


def list_runs(root: Path | None = None) -> list[str]:
    root = RUNS if root is None else root  # se lee al llamar, para las pruebas
    if not root.exists():
        return []
    runs = [p for p in root.iterdir() if (p / "config.json").exists()]
    return [p.name for p in sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)]


def load_run(name: str, root: Path | None = None) -> TrainingRun:
    root = RUNS if root is None else root  # se lee al llamar, para las pruebas
    folder = root / name
    histories, finished = {}, []
    for fold_dir in sorted(folder.glob("fold*")):
        fold = int(fold_dir.name.removeprefix("fold"))
        try:
            history = pd.read_csv(fold_dir / "history.csv")
        except (FileNotFoundError, pd.errors.EmptyDataError):
            continue
        histories[fold] = history
        later = folder / f"fold{fold + 1}"
        if later.exists() or (folder / "metrics.json").exists():
            finished.append(fold)
    return TrainingRun(
        name,
        _json(folder / "config.json") or {},
        histories,
        finished,
        _json(folder / "metrics.json"),
    )


def runs_table(root: Path | None = None) -> pd.DataFrame:
    root = RUNS if root is None else root  # se lee al llamar, para las pruebas
    rows = []
    for name in list_runs(root):
        run = load_run(name, root)
        m = run.metrics
        row = {
            "corrida": name,
            "modelo": run.config.get("model"),
            "partición": run.config.get("split"),
            "aumento": bool(run.config.get("augment")),
            "cubo (mm)": run.config.get("size"),
            "estado": "terminada" if m else f"fold {len(run.histories)} de {run.n_folds}",
        }
        if m:
            row |= {
                "AUC": m["all"]["auc"],
                "exactitud": m["all"]["accuracy"],
                "AUC LUNA16": m["by_dataset"].get("luna16", {}).get("auc"),
                "AUC LNDb": m["by_dataset"].get("lndb", {}).get("auc"),
            }
        rows.append(row)
    return pd.DataFrame(rows)


# Detector


@dataclass
class DetectorRun:
    name: str
    config: dict
    done: list[str]
    detections: pd.DataFrame
    seconds: list[float] = field(default_factory=list)
    started: float | None = None
    last_update: float | None = None
    metrics: dict | None = None  # metrics.json, solo cuando la corrida terminó

    @property
    def total(self) -> int:
        return int(self.config.get("series", len(self.done)))

    @property
    def finished(self) -> bool:
        return len(self.done) >= self.total

    def eta_seconds(self) -> float | None:
        remaining = self.total - len(self.done)
        if remaining <= 0 or not self.done:
            return None
        if self.seconds:
            per_scan = float(np.mean(self.seconds[-10:]))
        elif self.started and self.last_update:
            per_scan = (self.last_update - self.started) / len(self.done)
        else:
            return None
        return per_scan * remaining


def list_detector_runs(root: Path | None = None) -> list[str]:
    root = DETECTOR if root is None else root  # se lee al llamar, para las pruebas
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "done.txt").exists())


def load_detector_run(name: str, root: Path | None = None) -> DetectorRun:
    root = DETECTOR if root is None else root  # se lee al llamar, para las pruebas
    folder = root / name
    done_file = folder / "done.txt"
    done = done_file.read_text().split() if done_file.exists() else []
    try:
        detections = pd.read_csv(folder / "detections.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        detections = pd.DataFrame(
            columns=["seriesuid", "coordX", "coordY", "coordZ", "probability"]
        )
    seconds = []
    if (folder / "times.csv").exists():
        with open(folder / "times.csv", encoding="utf-8") as f:
            seconds = [float(r[1]) for r in csv.reader(f) if len(r) == 2]
    started = (folder / "detections.csv").stat().st_ctime if done else None
    last = done_file.stat().st_mtime if done else None
    return DetectorRun(
        name,
        _json(folder / "config.json") or {},
        done,
        detections,
        seconds,
        started,
        last,
        _json(folder / "metrics.json"),
    )


def data_root(config: dict, root: Path | None = None) -> str | None:
    """Carpeta con LUNA/ y LNDB/ para leer los estudios de una corrida del detector.

    Manda DEEPLUNG_DATOS (en Docker es /datos). Después va la ruta guardada en la corrida, si
    existe en este equipo. Una corrida hecha dentro del contenedor guarda /datos, que en Windows
    no existe: entonces se usa la carpeta de otra corrida que sí exista aquí.
    """
    root = DETECTOR if root is None else root  # se lee al llamar, para las pruebas
    first = [os.environ.get("DEEPLUNG_DATOS"), config.get("root")]
    # las demás corridas se leen solo si las dos primeras no sirven
    others = ((_json(p) or {}).get("root") for p in sorted(root.glob("*/config.json")))
    for candidate in itertools.chain(first, others):
        if candidate and Path(candidate).is_dir():
            return str(candidate)
    return None


def _by_series(path: Path) -> dict[str, tuple[list, list]]:
    out: dict[str, tuple[list, list]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xyz = [float(r[k]) for k in ("coordX", "coordY", "coordZ")]
            entry = out.setdefault(r["seriesuid"], ([], []))
            entry[0].append(xyz)
            entry[1].append(float(r["diameter_mm"]))
    return out


def load_annotations(folder: Path | None = None):
    """Nódulos e hallazgos ignorados de LUNA16, por serie."""
    folder = ANNOTATIONS if folder is None else folder
    return _by_series(folder / "annotations.csv"), _by_series(folder / "annotations_excluded.csv")


def diameter_from_volume(volume):
    """Diámetro (mm) de la esfera con ese volumen (mm³); -1 si no hay volumen."""
    v = np.asarray(volume, dtype=float)
    d = np.cbrt(6 * np.clip(v, 0, None) / np.pi)
    return np.where(np.isfinite(v) & (v > 0), d, -1.0)


def load_lndb(csv: Path, min_agreement: int = 1):
    """Nódulos de referencia e ignorados de LNDb por estudio, con la regla de LUNA16.

    Referencia: «nódulo» con diámetro (de la esfera de igual volumen) de 3 mm o más y
    acuerdo de al menos ``min_agreement`` lectores. Lo demás se ignora.
    """
    table = pd.read_csv(csv)
    table["seriesuid"] = table["LNDbID"].map(lambda i: f"LNDb-{int(i):04d}")
    table["diameter"] = diameter_from_volume(table["Volume"])
    reference = (
        (table["Nodule"] == 1) & (table["diameter"] >= 3) & (table["AgrLevel"] >= min_agreement)
    )
    out = []
    for subset in (table[reference], table[~reference]):
        groups = {}
        for uid, g in subset.groupby("seriesuid"):
            groups[uid] = (g[["x", "y", "z"]].to_numpy().tolist(), g["diameter"].tolist())
        out.append(groups)
    return out[0], out[1]


def scan_table(run: DetectorRun, nodules, ignored) -> tuple[pd.DataFrame, list]:
    """Resumen por estudio terminado y los emparejamientos para el FROC."""
    groups = dict(tuple(run.detections.groupby("seriesuid")))
    rows, results = [], []
    for uid in run.done:
        det = groups.get(uid)
        xyz = (
            det[["coordX", "coordY", "coordZ"]].to_numpy() if det is not None else np.empty((0, 3))
        )
        scores = det["probability"].to_numpy() if det is not None else np.empty(0)
        result = match_scan(xyz, scores, *nodules.get(uid, ([], [])), *ignored.get(uid, ([], [])))
        results.append(result)
        rows.append(
            {
                "estudio": uid,
                "nódulos": result.n_nodules,
                "encontrados": len(result.tp_scores),
                "detecciones": len(scores),
                "falsos > 0,5": int((result.fp_scores > 0.5).sum()),
            }
        )
    return pd.DataFrame(rows), results


SIZE_BINS = ((3, 6), (6, 10), (10, 20), (20, 40))


def size_table(run: DetectorRun, nodules, threshold: float = 0.5) -> pd.DataFrame:
    """Nódulos encontrados por rango de diámetro, en los estudios ya hechos.

    Un nódulo cuenta como encontrado si alguna detección cae a menos de su radio (la regla de
    LUNA16), con cualquier puntaje o con puntaje mayor que ``threshold``.
    """
    groups = dict(tuple(run.detections.groupby("seriesuid")))
    rows = []
    for uid in run.done:
        det = groups.get(uid)
        for xyz, diameter in zip(*nodules.get(uid, ([], [])), strict=True):
            best = 0.0
            if det is not None:
                d2 = ((det[["coordX", "coordY", "coordZ"]].to_numpy() - xyz) ** 2).sum(axis=1)
                near = det["probability"].to_numpy()[d2 < (diameter / 2) ** 2]
                best = float(near.max()) if len(near) else 0.0
            rows.append((diameter, best))
    out = []
    for low, high in SIZE_BINS:
        best = [b for d, b in rows if low <= d < high]
        found = sum(b > 0 for b in best)
        out.append(
            {
                "diámetro": f"{low} a {high} mm",
                "nódulos": len(best),
                "encontrados": found,
                f"puntaje > {threshold:g}": sum(b > threshold for b in best),
                "sensibilidad": found / len(best) if best else None,
            }
        )
    return pd.DataFrame(out)


def froc_table(results) -> pd.DataFrame | None:
    if not any(r.n_nodules for r in results):
        return None
    sens = froc(results)
    labels = ["1/8", "1/4", "1/2", "1", "2", "4", "8"]
    return pd.DataFrame(
        {"falsos por estudio": labels, "sensibilidad": sens, "fp": list(CPM_FP_RATES)}
    )


# Imágenes


def _to_gray(hu: np.ndarray, low: float = -1000.0, high: float = 400.0) -> np.ndarray:
    return (np.clip((hu - low) / (high - low), 0, 1) * 255).astype(np.uint8)


WINDOWS = {"pulmón": (-1000.0, 400.0), "mediastino": (-160.0, 240.0)}

# Colores del visor. Cada marca lleva además forma y texto, para no depender solo del color
COLORS = {
    "encontrado": "#22c55e",  # nódulo anotado con alguna detección encima
    "perdido": "#ef4444",  # nódulo anotado que el detector no marcó
    "acierto": "#f97316",  # detección que cae sobre un nódulo
    "falso positivo": "#e879f9",  # detección lejos de todo nódulo
    "ignorado": "#94a3b8",  # hallazgo que LUNA16 no cuenta
}


def viewer_marks(det: pd.DataFrame, nodules, ignored) -> list[dict]:
    """Marcas del visor para un estudio, ya clasificadas con la regla de LUNA16.

    ``det`` son las detecciones que se muestran (ya filtradas por puntaje); ``nodules`` e
    ``ignored`` son pares (centros, diámetros). Un nódulo es «encontrado» si alguna detección
    cae a menos de su radio; una detección es «acierto» si cae sobre un nódulo, «ignorado» si
    cae sobre un hallazgo ignorado y «falso positivo» en otro caso.
    """
    xyz = det[["coordX", "coordY", "coordZ"]].to_numpy(dtype=float).reshape(-1, 3)

    def inside(centers, diameters) -> np.ndarray:
        c = np.asarray(centers, dtype=float).reshape(-1, 3)
        d = np.asarray(diameters, dtype=float).reshape(-1)
        r2 = (np.where(d < 0, 10.0, d) / 2) ** 2
        return ((xyz[:, None] - c[None]) ** 2).sum(axis=-1) < r2[None]

    on_nodule = inside(*nodules)
    on_ignored = inside(*ignored).any(axis=1)
    marks = []
    for i, (center, d) in enumerate(zip(*nodules, strict=True)):
        status = "encontrado" if on_nodule[:, i].any() else "perdido"
        marks.append(
            {
                "xyz": list(center),
                "diameter": d,
                "color": COLORS[status],
                "text": f"nódulo {d:.0f} mm, {status}",
                "kind": "nódulo",
                "status": status,
            }
        )
    nodule_c = np.asarray(nodules[0], dtype=float).reshape(-1, 3)
    nodule_r2 = (np.asarray(nodules[1], dtype=float).reshape(-1) / 2) ** 2
    for center, d in zip(*ignored, strict=True):
        if (((nodule_c - np.asarray(center)) ** 2).sum(axis=1) < nodule_r2).any():
            continue  # el mismo nódulo, marcado también por radiólogos de minoría
        marks.append(
            {
                "xyz": list(center),
                "diameter": d if d > 0 else 10.0,
                "color": COLORS["ignorado"],
                "text": "ignorado",
                "kind": "ignorado",
                "status": "ignorado",
            }
        )
    has_size = "sizeX" in det
    for j, r in enumerate(det.itertuples()):
        if on_nodule[j].any():
            status = "acierto"
        elif on_ignored[j]:
            status = "ignorado"
        else:
            status = "falso positivo"
        marks.append(
            {
                "xyz": [r.coordX, r.coordY, r.coordZ],
                "diameter": float(max(r.sizeX, r.sizeY)) if has_size else 6.0,
                "color": COLORS[status],
                "text": f"{r.probability:.2f} {status}",
                "kind": "detección",
                "status": status,
                "shape": "square",
                "below": True,
            }
        )
    return marks


@lru_cache(maxsize=4)
def _font(size: int):
    """Una fuente con tildes. La que trae PIL no tiene «ó», así que se prueba la del sistema."""
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_slice(
    volume: Volume,
    center_xyz,
    marks: list[dict],
    half_mm: float | None = None,
    scale: int = 1,
    window: tuple[float, float] = WINDOWS["pulmón"],
    dz_mm: float = 0.0,
) -> Image.Image:
    """Corte axial que pasa por ``center_xyz`` con círculos en las marcas visibles.

    Cada marca es un dict con xyz, diámetro (mm), color, texto y, si se quiere, ``below``
    para poner el texto debajo y que no tape el de otra marca. Con ``half_mm`` se recorta
    un cuadrado alrededor del centro (zoom). ``window`` son los límites en HU y ``dz_mm``
    mueve el corte hacia arriba o abajo del centro.
    """
    x, y, z = center_xyz
    cx, cy, cz = volume.world_to_voxel([x, y, z + dz_mm])
    k = int(np.clip(round(cz), 0, volume.array.shape[0] - 1))
    gray = _to_gray(np.asarray(volume.array[k], dtype=np.float32), *window)
    x0 = y0 = 0
    if half_mm is not None:
        hx = int(half_mm / volume.spacing[0])
        hy = int(half_mm / volume.spacing[1])
        x0 = int(np.clip(round(cx) - hx, 0, max(gray.shape[1] - 2 * hx, 0)))
        y0 = int(np.clip(round(cy) - hy, 0, max(gray.shape[0] - 2 * hy, 0)))
        gray = gray[y0 : y0 + 2 * hy, x0 : x0 + 2 * hx]
    image = Image.fromarray(gray).convert("RGB")
    if scale != 1:
        image = image.resize((image.width * scale, image.height * scale), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    font = _font(16)
    for mark in marks:
        mx, my, mz = volume.world_to_voxel(mark["xyz"])
        radius_mm = max(mark["diameter"], 4.0) / 2
        dz = abs(mz - k) * volume.spacing[2]
        if dz > radius_mm + 2:
            continue  # la marca no corta este plano
        r = (radius_mm + 2) / volume.spacing[0] * scale
        px, py = (mx - x0) * scale, (my - y0) * scale
        box = [px - r, py - r, px + r, py + r]
        if mark.get("shape") == "square":
            draw.rectangle(box, outline=mark["color"], width=2)
        else:
            draw.ellipse(box, outline=mark["color"], width=2)
        if mark.get("text"):
            ty = py + r - 14 if mark.get("below") else py - r - 4
            draw.text((px + r + 4, ty), mark["text"], fill=mark["color"], font=font)
    return image


# Nodo de investigación (scripts/nodo_investigacion.py). Solo seudónimos y conteos.

NODE_LOG_COLUMNS = [
    "completada",
    "seudonimo",
    "cortes",
    "estado",
    "motivo",
    "segundos",
    "detecciones",
    "detecciones_05",
]
NODE_ALIVE_SECONDS = 10  # el nodo escribe su estado cada 2 s


@dataclass
class NodeState:
    name: str
    status: dict | None  # estado.json; None si el nodo nunca lo escribió
    log: pd.DataFrame  # registro.csv, lo más reciente primero
    reception: list[tuple[str, int]] = field(default_factory=list)  # (serie, cortes) en disco
    processing: list[str] = field(default_factory=list)

    @property
    def alive(self) -> bool:
        status = self.status
        return bool(
            status
            and not status.get("detenido")
            and time.time() - float(status.get("actualizado", 0)) < NODE_ALIVE_SECONDS
        )


def list_nodes(root: Path | None = None) -> list[str]:
    """Carpetas del nodo dentro de outputs/: la de uso normal (nodo) primero."""
    root = OUTPUTS if root is None else root
    found = [
        d.name
        for d in root.glob("nodo*")
        if d.is_dir()
        and any((d / n).exists() for n in ("registro.csv", "estado.json", "recepcion"))
    ]
    return sorted(found, key=lambda name: (name != "nodo", name))


def load_node(name: str, root: Path | None = None) -> NodeState:
    folder = (OUTPUTS if root is None else root) / name
    try:
        log = pd.read_csv(folder / "registro.csv", dtype={"seudonimo": str, "motivo": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        log = pd.DataFrame(columns=NODE_LOG_COLUMNS)
    log["motivo"] = log["motivo"].fillna("")
    reception = [
        (d.name, sum(1 for _ in d.glob("*.dcm")))
        for d in sorted((folder / "recepcion").glob("*"))
        if d.is_dir()
    ]
    processing = [
        d.name.split("_")[0] for d in sorted((folder / "procesando").glob("*")) if d.is_dir()
    ]
    return NodeState(
        name=name,
        status=_json(folder / "estado.json"),
        log=log.iloc[::-1].reset_index(drop=True),
        reception=reception,
        processing=processing,
    )


def node_result(name: str, pseudonym: str, completed: str, root: Path | None = None) -> dict | None:
    """El JSON de un análisis del registro (la misma serie puede tener varios)."""
    folder = (OUTPUTS if root is None else root) / name / "resultados"
    for path in sorted(folder.glob(f"{pseudonym}*.json")):
        result = _json(path)
        if (
            result
            and result.get("seudonimo") == pseudonym
            and result.get("completada") == completed
        ):
            return result
    return None


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours} h {rest // 60:02d} min" if hours else f"{rest // 60} min {rest % 60:02d} s"


def age(timestamp: float | None) -> str:
    return "-" if timestamp is None else f"hace {format_duration(time.time() - timestamp)}"
