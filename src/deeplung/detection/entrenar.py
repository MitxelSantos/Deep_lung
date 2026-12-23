"""Entrena el RetinaNet de MONAI con la receta del bundle (LUNA16, LNDb y, con aval, el hospital).

Sigue ``configs/train.json`` del bundle ``lung_nodule_ct_detection``: ResNet50 con FPN, anclas
de 6x8x4, 8x6x5 y 10x10x6 vóxeles, ATSS, muestreo de negativos difíciles, SGD con Nesterov,
calentamiento de 10 épocas y luego la tasa se divide por 10 cada 160. Las diferencias son
deliberadas y están en la configuración:

- La validación mide el CPM de LUNA16 (la métrica oficial) en vez del mAP de COCO con IoU 0,1.
  Por eso el mejor modelo es el de mejor CPM, no el que mejor solapa cajas.
- La partición es por fold oficial y por paciente (ver ``datos.split``).
- Cada época guarda un punto de control completo; con ``--reanudar`` se sigue donde quedó.
  En una GPU alquilada esto evita pagar dos veces lo que se perdió por un corte.

El resultado, ``mejor.pt``, tiene el mismo formato que los pesos del bundle, así que
``scripts/evaluar_detector.py --weights`` lo evalúa igual que al modelo publicado.

Uso (PowerShell, en la carpeta del proyecto):
    python -m deeplung.detection.entrenar configs\\detector_luna_lndb.yaml --root D:\\ruta\\datos
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml

from deeplung.detect import Grid, boxes_to_world, build_monai_retinanet
from deeplung.detection.datos import load_studies, split
from deeplung.detection.muestras import augmentation, sample_crops, window
from deeplung.evaluate import CPM_FP_RATES, froc, match_scan
from deeplung.progress import console, keep_awake, make_progress


@dataclass(frozen=True)
class Config:
    nombre: str
    cache: str
    conjuntos: dict
    particion: dict = field(
        default_factory=lambda: {
            "prueba": {"luna16": [0], "lndb": [0]},
            "validacion": {"luna16": [1], "lndb": [1]},
        }
    )
    red: str = "resnet50"
    recorte: tuple[int, int, int] = (192, 192, 80)
    lote: int = 4  # recortes por paso, todos del mismo estudio, como el bundle
    epocas: int = 300
    tasa: float = 0.01
    calentamiento: int = 10
    paso_tasa: int = 160
    validar_cada: int = 5
    ventana_validacion: tuple[int, int, int] = (512, 512, 192)
    max_validacion: int | None = None  # None: todos los estudios de validación
    max_entrenamiento: int | None = None  # solo para pruebas: primero los que tienen nódulos
    pasos_por_epoca: int | None = None  # None: un paso por estudio de entrenamiento
    amp: bool = False  # la GTX 1650 solo va bien en fp32; en una A100 conviene True
    semilla: int = 0
    # True: mismos resultados en cada corrida. False: cuDNN elige los algoritmos más rápidos
    # (suele acelerar las convoluciones 3D), a cambio de pequeñas diferencias entre corridas.
    determinista: bool = True
    trabajadores: int = 0
    inicializar_desde: str | None = None  # pesos previos para afinar (p. ej., con el hospital)


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("recorte", "ventana_validacion"):
        if key in raw:
            raw[key] = tuple(raw[key])
    return Config(**raw)


def used_studies(config: Config, root: Path) -> dict:
    """Partición y estudios que usa esta configuración (con los límites de prueba aplicados)."""
    groups = split(load_studies(root, config.conjuntos), config.particion)

    def with_nodules_first(studies):
        return sorted(studies, key=lambda s: (not s.nodules, s.id))

    return {
        **groups,
        "entrenamiento": with_nodules_first(groups["entrenamiento"])[: config.max_entrenamiento],
        "validacion": with_nodules_first(groups["validacion"])[: config.max_validacion],
    }


def load_metas(cache: Path, studies) -> list[dict]:
    metas = []
    for s in studies:
        meta_file = cache / f"{s.id}.json"
        if not meta_file.exists():
            raise SystemExit(f"Falta {s.id} en {cache}: corre antes deeplung.detection.cache")
        metas.append(json.loads(meta_file.read_text(encoding="utf-8")))
    return metas


def lr_factor(epoch: int, warmup: int, step: int) -> float:
    """Calentamiento lineal y después ÷10 cada ``step`` épocas (época desde 0)."""
    warm = min(1.0, (epoch + 1) / warmup) if warmup else 1.0
    return warm * 0.1 ** (max(0, epoch - warmup) // step)


class Crops(torch.utils.data.Dataset):
    """Un elemento = ``lote`` recortes aumentados de un estudio, reproducibles por época."""

    def __init__(self, metas, cache: Path, config: Config):
        self.metas, self.cache, self.config = metas, cache, config
        self.epoch = 0
        self.transform = augmentation(config.semilla)

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, i):
        meta = self.metas[i]
        seed = (self.config.semilla, self.epoch, i)
        rng = np.random.default_rng(seed)
        self.transform.set_random_state(seed=int(rng.integers(2**31)))
        image = np.load(self.cache / f"{meta['id']}.npy", mmap_mode="r")
        boxes = np.asarray(meta["boxes"], dtype=float).reshape(-1, 6)
        crops = sample_crops(image, boxes, self.config.recorte, self.config.lote, rng)
        return [self.transform(c) for c in crops]


def build_detector(config: Config, device):
    detector = build_monai_retinanet(device, config.red)
    detector.set_atss_matcher(num_candidates=4, center_in_gt=False)
    detector.set_hard_negative_sampler(
        batch_size_per_image=64, positive_fraction=0.3, pool_size=20, min_neg=16
    )
    detector.set_box_selector_parameters(
        score_thresh=0.02, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
    )
    detector.set_sliding_window_inferer(
        roi_size=list(config.ventana_validacion),
        overlap=0.25,
        sw_batch_size=1,
        mode="constant",
        device="cpu",
    )
    if config.inicializar_desde:
        state = torch.load(config.inicializar_desde, map_location=device, weights_only=True)
        detector.network.load_state_dict(state.get("model", state))
    return detector


@torch.no_grad()
def validate(detector, metas, cache: Path, device, amp: bool) -> dict:
    """CPM de LUNA16 sobre los estudios de validación completos (ventana deslizante)."""
    detector.eval()
    scans = []
    for meta in metas:
        image = torch.from_numpy(window(np.load(cache / f"{meta['id']}.npy")))[None].to(device)
        with torch.autocast(device.type, enabled=amp):
            out = detector([image], use_inferer=True)[0]
        grid = Grid(np.array(meta["start"]), np.array(meta["step"]), tuple(meta["shape"]))
        centers, _ = boxes_to_world(out["box"].float().cpu().numpy(), grid)
        nod = np.asarray(meta["nodules"], dtype=float).reshape(-1, 4)
        ign = np.asarray(meta["ignored"], dtype=float).reshape(-1, 4)
        scores = out["label_scores"].float().cpu().numpy()
        scans.append(match_scan(centers, scores, nod[:, :3], nod[:, 3], ign[:, :3], ign[:, 3]))
    sens = froc(scans)
    return {
        "cpm": float(sens.mean()),
        "froc": {str(r): float(v) for r, v in zip(CPM_FP_RATES, sens, strict=True)},
        "estudios": len(scans),
        "nodulos": int(sum(s.n_nodules for s in scans)),
    }


def check_same_run(out: Path, config: Config, partition: dict) -> None:
    """Al reanudar, la configuración y la partición deben ser las del punto de control.

    Solo se permite cambiar el número de épocas (para alargar un entrenamiento).
    """
    saved = json.loads((out / "config.json").read_text(encoding="utf-8"))
    saved.pop("environment", None)
    now = json.loads(json.dumps(asdict(config)))
    changed = sorted(
        k for k in saved.keys() | now.keys() if k != "epocas" and saved.get(k) != now.get(k)
    )
    if changed:
        raise SystemExit(f"La configuración cambió desde el punto de control: {changed}")
    old = json.loads((out / "particion.json").read_text(encoding="utf-8"))
    if old != partition:
        raise SystemExit("La partición cambió desde el punto de control")


def write_history(path: Path, history: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    # En orden de aparición: val_cpm solo existe en las épocas con validación
    columns = list(dict.fromkeys(k for h in history for k in h))
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(path)


def rng_state() -> dict:
    """Estado de todos los generadores: el muestreo de negativos de MONAI usa el de torch."""
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def set_rng_state(state: dict) -> None:
    # torch exige los estados como ByteTensor en la CPU, aunque el punto de control
    # se haya cargado en otro dispositivo
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = not deterministic
    # Algunas operaciones 3D de CUDA no tienen versión determinista: se avisa y se sigue.
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def train(config: Config, root: Path, out_root: Path, resume: bool = False, progress=True) -> dict:
    out = out_root / config.nombre
    last = out / "ultimo.pt"
    # Una carpeta sin ultimo.pt es de una corrida que falló antes de su primera época: se reusa
    if last.exists() and not resume:
        raise SystemExit(f"{out} ya tiene un entrenamiento; usa --reanudar o cambia el nombre")
    if resume and not last.exists():
        raise SystemExit(f"No hay punto de control en {out}; córrelo sin --reanudar")
    seed_everything(config.semilla, config.determinista)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(config.cache)

    groups = used_studies(config, root)
    train_metas = load_metas(cache, groups["entrenamiento"])
    val_metas = load_metas(cache, groups["validacion"])
    if val_metas and not any(m["boxes"] for m in val_metas):
        raise SystemExit("La validación no tiene nódulos: el CPM no se puede calcular")
    partition = {k: [s.id for s in v] for k, v in groups.items()}
    if resume:
        check_same_run(out, config, partition)
    out.mkdir(parents=True, exist_ok=True)
    environment = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (out / "config.json").write_text(
        json.dumps({**asdict(config), "environment": environment}, indent=2), encoding="utf-8"
    )
    (out / "particion.json").write_text(json.dumps(partition, indent=1), encoding="utf-8")

    detector = build_detector(config, device)
    optimizer = torch.optim.SGD(
        detector.network.parameters(),
        lr=config.tasa,
        momentum=0.9,
        weight_decay=3e-5,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: lr_factor(e, config.calentamiento, config.paso_tasa)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=config.amp)
    start_epoch, best, history = 0, {"cpm": -1.0, "epoca": 0}, []
    if resume:
        # en la CPU: el modelo y el optimizador copian sus tensores al dispositivo al
        # cargarlos, y los estados aleatorios deben quedarse en la CPU
        state = torch.load(last, map_location="cpu", weights_only=False)
        detector.network.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best, history = state["epoch"], state["best"], state["history"]
        set_rng_state(state["rng"])
        console.print(f"Se reanuda desde la época {start_epoch + 1}")

    dataset = Crops(train_metas, cache, config)
    steps = config.pasos_por_epoca or len(dataset)
    bar = make_progress() if progress else None
    with keep_awake(), bar or _Null():
        if bar:
            epoch_task = bar.add_task(
                "épocas", total=config.epocas, completed=start_epoch, info=_info(best)
            )
            step_task = bar.add_task("  pasos", total=steps, info="")
        for epoch in range(start_epoch, config.epocas):
            dataset.epoch = epoch
            generator = torch.Generator().manual_seed(config.semilla * 1000 + epoch)
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=1,
                sampler=torch.utils.data.RandomSampler(
                    dataset,
                    replacement=steps > len(dataset),
                    num_samples=steps,
                    generator=generator,
                ),
                num_workers=config.trabajadores,
                pin_memory=device.type == "cuda",  # copia a la GPU sin bloquear
                collate_fn=first,
            )
            detector.train()
            began, totals = time.perf_counter(), {"cls": 0.0, "reg": 0.0}
            if bar:
                bar.reset(step_task, total=steps, description=f"  época {epoch + 1}")
            for n, crops in enumerate(loader, 1):
                images = [c["image"].to(device, non_blocking=True) for c in crops]
                targets = [
                    {
                        "box": c["box"].to(device, non_blocking=True),
                        "label": c["label"].to(device, non_blocking=True),
                    }
                    for c in crops
                ]
                with torch.autocast(device.type, enabled=config.amp):
                    losses = detector(images, targets)
                loss = losses[detector.cls_key] + losses[detector.box_reg_key]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Pérdida no finita en la época {epoch + 1}")
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                totals["cls"] += losses[detector.cls_key].item()
                totals["reg"] += losses[detector.box_reg_key].item()
                if bar:
                    bar.update(
                        step_task,
                        advance=1,
                        info=f"clasificación {totals['cls'] / n:.3f}  "
                        f"cajas {totals['reg'] / n:.3f}",
                    )
            row = {
                "epoch": epoch + 1,
                "train_loss": (totals["cls"] + totals["reg"]) / steps,
                "loss_cls": totals["cls"] / steps,
                "loss_box": totals["reg"] / steps,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - began,
            }
            scheduler.step()
            if val_metas and ((epoch + 1) % config.validar_cada == 0 or epoch + 1 == config.epocas):
                metrics = validate(detector, val_metas, cache, device, config.amp)
                row["val_cpm"] = metrics["cpm"]
                if metrics["cpm"] > best["cpm"]:
                    best = {"cpm": metrics["cpm"], "epoca": epoch + 1, **metrics}
                    torch.save({"model": detector.network.state_dict()}, out / "mejor.pt")
            history.append(row)
            write_history(out / "history.csv", history)
            torch.save(
                {
                    "model": detector.network.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch + 1,
                    "best": best,
                    "history": history,
                    "rng": rng_state(),
                },
                last.with_suffix(".tmp"),
            )
            last.with_suffix(".tmp").replace(last)
            if bar:
                bar.update(epoch_task, advance=1, info=_info(best))

    result = {
        "mejor": best,
        "epocas": len(history),
        "estudios": {k: len(v) for k, v in groups.items()},
        "nodulos_entrenamiento": int(sum(len(m["boxes"]) for m in train_metas)),
    }
    if device.type == "cuda":
        result["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    from deeplung.tracking import log_detector_training

    log_detector_training(out)
    return result


def first(batch):
    """Cada elemento ya es un lote de recortes (con nombre para poder usar trabajadores)."""
    return batch[0]


def _info(best: dict) -> str:
    return f"mejor CPM {best['cpm']:.3f} (época {best['epoca']})" if best["cpm"] >= 0 else ""


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--root", type=Path, required=True, help="carpeta con LUNA/ y LNDB/")
    parser.add_argument("--out", type=Path, default=Path("outputs/detector_entrenado"))
    parser.add_argument("--reanudar", action="store_true", help="seguir desde ultimo.pt")
    args = parser.parse_args(argv)
    result = train(load_config(args.config), args.root, args.out, args.reanudar)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
