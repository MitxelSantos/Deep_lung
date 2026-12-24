"""Entrena clasificadores de cubos con validación cruzada.

Uso: python -m deeplung.train configs/resnet29_patient.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

# CUDA lo exige para operaciones deterministas; debe fijarse antes de usar la GPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml

from deeplung.data.cubes import CubeSet, augment, center_crop, load_cubes
from deeplung.data.privacy import policy_for, require_allowed
from deeplung.data.splits import assert_disjoint, patient_folds
from deeplung.evaluate import auc_interval, roc_auc, sensitivity_specificity
from deeplung.models import build_model
from deeplung.progress import console, keep_awake, make_progress
from deeplung.tracking import log_training_run


@dataclass(frozen=True)
class Config:
    name: str
    model: str
    cubes: str
    datasets: list[str]
    split: str  # "patient", o "cube" solo para comparar con la partición de la tesis
    size: int = 16  # mm por lado, con vóxeles de 1 mm
    jitter: int = 0  # desplazamiento máximo en vóxeles; 0 y augment=False como la tesis
    augment: bool = False
    n_folds: int = 5
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 2e-4
    max_epochs: int = 60
    patience: int = 12
    window: tuple[float, float] = (-1000.0, 600.0)
    seed: int = 0


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as f:
        config = Config(**yaml.safe_load(f))
    if config.split not in ("patient", "cube"):
        raise ValueError("split debe ser 'patient' o 'cube'")
    if config.jitter and not config.augment:
        raise ValueError("jitter solo se aplica con augment: true")
    for dataset in config.datasets:
        require_allowed(policy_for(dataset))
    return config


def assign_folds(cubes: CubeSet, config: Config) -> np.ndarray:
    if config.split == "cube":
        order = np.random.default_rng(config.seed).permutation(len(cubes))
        folds = np.empty(len(cubes), dtype=int)
        folds[order] = np.arange(len(cubes)) % config.n_folds
        return folds
    counts = Counter({p: 0 for p in cubes.patients.tolist()})
    counts.update(cubes.patients[cubes.is_nodule].tolist())
    by_patient = patient_folds(counts, config.n_folds, config.seed)
    return np.array([by_patient[p] for p in cubes.patients.tolist()])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def _normalize(hu: np.ndarray, config: Config, device: torch.device) -> torch.Tensor:
    low, high = config.window
    x = torch.from_numpy(hu).to(device, torch.float32)[:, None]
    return (x.clamp(low, high) - low) / (high - low)


@torch.no_grad()
def predict(model, cubes: CubeSet, rows, config: Config, device) -> np.ndarray:
    model.eval()
    logits = [
        model(center_crop(_normalize(cubes.hu[chunk], config, device), config.size))[:, 0].cpu()
        for chunk in np.array_split(rows, max(1, len(rows) // 128))
    ]
    return torch.cat(logits).numpy()


def write_history(path: Path, history: list[dict]) -> None:
    """Reescribe el historial completo; se llama en cada época para verlo en vivo."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(path)


def train_fold(
    cubes: CubeSet, folds, fold: int, config: Config, device, out: Path, progress=None
) -> np.ndarray:
    """Entrena un fold y devuelve los puntajes (probabilidades) de su prueba."""
    val_fold = (fold + 1) % config.n_folds
    test = np.flatnonzero(folds == fold)
    val = np.flatnonzero(folds == val_fold)
    train = np.flatnonzero((folds != fold) & (folds != val_fold))
    if config.split == "patient":
        assert_disjoint(
            train=cubes.patients[train], val=cubes.patients[val], test=cubes.patients[test]
        )

    seed_everything(config.seed + fold)
    rng = np.random.default_rng(config.seed + fold)
    generator = torch.Generator().manual_seed(config.seed + fold)
    model = build_model(config.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.1**0.5, patience=5, min_lr=5e-7
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    labels = torch.from_numpy(cubes.is_nodule.astype(np.float32))

    out.mkdir(parents=True)
    best_loss, best_epoch, history = float("inf"), 0, []
    n_batches = len(train) // config.batch_size
    if progress is not None:
        fold_task = progress.add_task(
            f"fold {fold + 1}/{config.n_folds}", total=config.max_epochs, info=""
        )
        epoch_task = progress.add_task("  época", total=n_batches, info="")
    for epoch in range(1, config.max_epochs + 1):
        if progress is not None:
            progress.reset(epoch_task, total=n_batches, description=f"  época {epoch}")
        start = time.perf_counter()
        model.train()
        total = 0.0
        order = rng.permutation(train)
        # El último lote incompleto se descarta: con pocos cubos, BatchNorm es inestable.
        for i in range(0, len(order) - config.batch_size + 1, config.batch_size):
            rows = order[i : i + config.batch_size]
            x = _normalize(cubes.hu[rows], config, device)
            if config.augment:
                x = augment(center_crop(x, config.size + 2 * config.jitter), config.size, generator)
            else:
                x = center_crop(x, config.size)
            loss = loss_fn(model(x)[:, 0], labels[rows].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
            if progress is not None:
                done = i // config.batch_size + 1
                progress.update(epoch_task, advance=1, info=f"pérdida {total / done:.3f}")
        train_loss = total / (len(order) // config.batch_size)

        val_logits = predict(model, cubes, val, config, device)
        val_loss = loss_fn(torch.from_numpy(val_logits), labels[val]).item()
        if not np.isfinite(train_loss + val_loss):
            raise RuntimeError(f"Pérdida no finita en la época {epoch}")
        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": roc_auc(cubes.is_nodule[val], val_logits),
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - start,
            }
        )
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), out / "best.pt")
        write_history(out / "history.csv", history)
        if progress is not None:
            progress.update(
                fold_task,
                advance=1,
                info=f"val pérdida {val_loss:.3f}  val AUC {history[-1]['val_auc']:.3f}"
                f"  mejor época {best_epoch}",
            )
        if epoch - best_epoch >= config.patience:
            break

    if progress is not None:
        progress.update(fold_task, total=len(history))
        progress.remove_task(epoch_task)
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    logits = predict(model, cubes, test, config, device)
    seconds = sum(h["seconds"] for h in history)
    auc = roc_auc(cubes.is_nodule[test], logits)
    console.print(
        f"fold {fold}: AUC de prueba [bold]{auc:.3f}[/], mejor época {best_epoch} de "
        f"{len(history)}, {seconds:.0f} s"
    )
    return 1 / (1 + np.exp(-logits.astype(float)))


def summarize(cubes: CubeSet, folds, scores: np.ndarray) -> dict:
    """Métricas sobre las predicciones de prueba de todos los folds, con umbral 0,5."""
    return summarize_arrays(cubes.is_nodule, cubes.datasets, cubes.patients, folds, scores)


def summarize_arrays(is_nodule, datasets, patients, folds, scores) -> dict:
    """Como ``summarize``, a partir de arreglos (por ejemplo, leídos de predictions.csv).

    Un conjunto con una sola clase (los negativos difíciles solo tienen negativos) no tiene AUC
    ni sensibilidad: se informa su especificidad, o su sensibilidad si solo tiene nódulos.
    """
    is_nodule = np.asarray(is_nodule, dtype=bool)
    datasets, patients = np.asarray(datasets), np.asarray(patients)
    folds, scores = np.asarray(folds), np.asarray(scores, dtype=float)

    def metrics(mask) -> dict:
        y, s = is_nodule[mask], scores[mask]
        if y.all() or not y.any():
            hits = (s >= 0.5) == y
            key = "sensitivity" if y.all() else "specificity"
            return {
                "n": int(mask.sum()),
                "nodules": int(y.sum()),
                "accuracy": float(hits.mean()),
                key: float(hits.mean()),
                "mean_score": float(s.mean()),
            }
        sensitivity, specificity = sensitivity_specificity(y, s, 0.5)
        low, high = auc_interval(y, s, patients[mask])
        return {
            "n": int(mask.sum()),
            "nodules": int(y.sum()),
            "auc": roc_auc(y, s),
            "auc_ci95": [low, high],
            "accuracy": float(((s >= 0.5) == y).mean()),
            "sensitivity": sensitivity,
            "specificity": specificity,
        }

    everything = np.ones(len(is_nodule), dtype=bool)
    in_other_fold = [
        len(set(patients[folds == k]) & set(patients[folds != k])) for k in np.unique(folds)
    ]
    return {
        "all": metrics(everything),
        "by_dataset": {str(d): metrics(datasets == d) for d in np.unique(datasets)},
        "fold_auc": [roc_auc(is_nodule[folds == k], scores[folds == k]) for k in np.unique(folds)],
        "patients_shared_between_folds": sum(in_other_fold),
    }


def summarize_folder(folder: Path) -> dict:
    """Rehace metrics.json desde predictions.csv (por ejemplo, si el resumen falló al final)."""
    import pandas as pd

    p = pd.read_csv(folder / "predictions.csv")
    result = summarize_arrays(p["is_nodule"], p["dataset"], p["patient"], p["fold"], p["score"])
    (folder / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log_training_run(folder)
    return result


def run(config: Config, out_root: Path, show_progress: bool = True) -> dict:
    out = out_root / config.name
    if out.exists():
        raise SystemExit(f"{out} ya existe; cambia name en la configuración")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cubes = load_cubes(config.cubes, config.datasets, config.size + 2 * config.jitter)
    folds = assign_folds(cubes, config)
    out.mkdir(parents=True)
    environment = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (out / "config.json").write_text(
        json.dumps({**asdict(config), "environment": environment}, indent=2), encoding="utf-8"
    )

    scores = np.full(len(cubes), np.nan)
    progress = make_progress() if show_progress else None
    if progress is not None:
        progress.start()
    try:
        with keep_awake():  # que Windows no se suspenda en un entrenamiento largo
            for fold in range(config.n_folds):
                scores[folds == fold] = train_fold(
                    cubes, folds, fold, config, device, out / f"fold{fold}", progress
                )
    finally:
        if progress is not None:
            progress.stop()

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["patient", "dataset", "fold", "is_nodule", "score"])
        writer.writerows(
            zip(
                cubes.patients,
                cubes.datasets,
                folds,
                cubes.is_nodule.astype(int),
                scores,
                strict=True,
            )
        )
    result = summarize(cubes, folds, scores)
    if device.type == "cuda":
        result["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log_training_run(out)  # en MLflow, si está instalado
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Entrena un clasificador de cubos")
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=Path("outputs/runs"))
    parser.add_argument(
        "--resumen", type=Path, help="solo rehacer metrics.json de esta corrida terminada"
    )
    args = parser.parse_args(argv)
    if args.resumen:
        print(json.dumps(summarize_folder(args.resumen), indent=2))
    elif args.config:
        print(json.dumps(run(load_config(args.config), args.out), indent=2))
    else:
        parser.error("falta la configuración (o --resumen)")


if __name__ == "__main__":
    main()
