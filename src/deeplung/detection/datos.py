"""Estudios para entrenar el detector: LUNA16, LNDb y, con aval, el hospital.

Cada estudio lleva su paciente, su fold oficial y sus nódulos en coordenadas del mundo (LPS, mm),
las mismas de los CSV. La partición se hace por fold oficial y por paciente, nunca por recorte:

- LUNA16: los 10 subconjuntos del reto (``official_folds.csv``). En LUNA16 cada serie cuenta
  como un paciente, igual que en la evaluación oficial.
- LNDb: los 4 folds oficiales (``trainFolds.csv``), un estudio por paciente.
- Hospital: un CSV propio con fold por paciente. Solo se abre con la referencia del aval escrito
  y en un equipo marcado como del hospital (``DEEPLUNG_SITE=hospital``); ver
  docs/datos_clinicos.md.

Los hallazgos que la evaluación ignora se guardan aparte: no son nódulos para entrenar, pero
tampoco cuentan como falsos positivos al validar.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from deeplung import panel
from deeplung.data.privacy import PUBLIC, DataPolicy, require_allowed
from deeplung.data.splits import assert_disjoint, load_lndb_folds

LUNA_FOLDS = panel.ROOT / "data/external/luna16/official_folds.csv"
HOSPITAL_COLUMNS = ("estudio", "paciente", "fold", "ruta", "x", "y", "z", "diametro_mm")


@dataclass
class Study:
    id: str  # nombre del estudio, único entre conjuntos
    dataset: str
    patient: str  # clave "conjunto/paciente" para la partición
    fold: int
    image: Path  # .mhd o carpeta DICOM
    nodules: list[tuple[float, float, float, float]] = field(default_factory=list)  # x y z d
    ignored: list[tuple[float, float, float, float]] = field(default_factory=list)


def _pairs(groups: dict, uid: str) -> list[tuple[float, float, float, float]]:
    xyz, diameters = groups.get(uid, ([], []))
    return [(*map(float, c), float(d)) for c, d in zip(xyz, diameters, strict=True)]


def luna16(root: Path, folds_csv: Path = LUNA_FOLDS) -> list[Study]:
    nodules, ignored = panel.load_annotations()
    with open(folds_csv, newline="", encoding="utf-8") as f:
        folds = {r["patient_id"]: int(r["fold"]) for r in csv.DictReader(f)}
    data = root / "LUNA" / "Data"
    missing = {uid for uid in folds if not (data / f"{uid}.mhd").exists()}
    if missing:
        # Por ejemplo, en una máquina con solo algunos subconjuntos descargados
        print(f"Aviso: faltan {len(missing)} de {len(folds)} estudios de LUNA16 en {data}")
    return [
        Study(
            uid,
            "luna16",
            f"luna16/{uid}",
            fold,
            root / "LUNA" / "Data" / f"{uid}.mhd",
            _pairs(nodules, uid),
            _pairs(ignored, uid),
        )
        for uid, fold in sorted(folds.items())
        if uid not in missing
    ]


def lndb(root: Path) -> list[Study]:
    csv_gt = root / "LNDB" / "trainset_csv" / "trainNodules_gt.csv"
    nodules, ignored = panel.load_lndb(csv_gt)
    folds = load_lndb_folds(root / "LNDB" / "trainset_csv" / "trainFolds.csv")
    return [
        Study(
            uid,
            "lndb",
            f"lndb/{uid}",
            fold,
            root / "LNDB" / "Data" / f"{uid}.mhd",
            _pairs(nodules, uid),
            _pairs(ignored, uid),
        )
        for uid, fold in sorted(folds.items())
        if (root / "LNDB" / "Data" / f"{uid}.mhd").exists()
    ]


def hospital(labels_csv: Path, approval_ref: str | None) -> list[Study]:
    """Estudios del hospital ya anonimizados, con nódulos confirmados por un radiólogo.

    El CSV tiene una fila por nódulo (o una fila sin x, y, z para un estudio sin nódulos) con las
    columnas de ``HOSPITAL_COLUMNS``. ``paciente`` es un código interno, nunca un documento.
    """
    require_allowed(DataPolicy("hospital", is_clinical=True, approval_ref=approval_ref))
    studies: dict[str, Study] = {}
    with open(labels_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(HOSPITAL_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Faltan columnas en el CSV del hospital: {sorted(missing)}")
        for r in reader:
            known = studies.get(r["estudio"])
            if known is not None and (
                known.patient != f"hospital/{r['paciente']}"
                or known.fold != int(r["fold"])
                or known.image != Path(r["ruta"])
            ):
                # Un error de digitación aquí escondería una fuga entre folds
                raise ValueError(f"El estudio {r['estudio']} tiene filas con datos distintos")
            study = studies.setdefault(
                r["estudio"],
                Study(
                    f"hospital-{r['estudio']}",
                    "hospital",
                    f"hospital/{r['paciente']}",
                    int(r["fold"]),
                    Path(r["ruta"]),
                ),
            )
            if r["x"].strip():
                study.nodules.append(
                    (float(r["x"]), float(r["y"]), float(r["z"]), float(r["diametro_mm"]))
                )
    folds = defaultdict(set)
    for s in studies.values():
        folds[s.patient].add(s.fold)
    if any(len(v) > 1 for v in folds.values()):
        raise ValueError("Un paciente del hospital tiene estudios en folds distintos")
    return sorted(studies.values(), key=lambda s: s.id)


def load_studies(root: Path, sources: dict) -> list[Study]:
    """Carga los conjuntos pedidos en la configuración (claves: luna16, lndb, hospital)."""
    out: list[Study] = []
    for name, options in sources.items():
        options = options or {}
        if name == "luna16":
            require_allowed(PUBLIC["luna16"])
            out += luna16(root, Path(options.get("folds", LUNA_FOLDS)))
        elif name == "lndb":
            require_allowed(PUBLIC["lndb"])
            out += lndb(root)
        elif name == "hospital":
            out += hospital(Path(options["etiquetas"]), options.get("aval"))
        else:
            raise ValueError(f"{name}: conjunto desconocido")
    return out


def split(studies: list[Study], plan: dict) -> dict[str, list[Study]]:
    """Reparte por fold oficial: ``plan`` dice qué folds de cada conjunto son prueba y validación.

    Lo que no es prueba ni validación es entrenamiento. Falla si un paciente queda en dos grupos.
    """
    groups: dict[str, list[Study]] = {"entrenamiento": [], "validacion": [], "prueba": []}
    for s in studies:
        if s.fold in plan.get("prueba", {}).get(s.dataset, []):
            groups["prueba"].append(s)
        elif s.fold in plan.get("validacion", {}).get(s.dataset, []):
            groups["validacion"].append(s)
        else:
            groups["entrenamiento"].append(s)
    assert_disjoint(**{k: [s.patient for s in v] for k, v in groups.items()})
    return groups
