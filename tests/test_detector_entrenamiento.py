"""Entrenamiento del detector propio, en CPU y con volúmenes sintéticos diminutos."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deeplung.data.privacy import PrivacyError
from deeplung.detect import Grid, boxes_to_world
from deeplung.detection import entrenar
from deeplung.detection.cache import boxes_in_grid
from deeplung.detection.datos import Study, hospital, split
from deeplung.detection.muestras import sample_crops


def study(i, dataset="luna16", fold=2, nodules=()):
    return Study(f"s{i}", dataset, f"{dataset}/p{i}", fold, Path(f"s{i}.mhd"), list(nodules))


def test_split_uses_official_folds_and_never_shares_patients():
    studies = [study(0, fold=0), study(1, fold=1), study(2), study(3, "lndb", 0), study(4, "lndb")]
    plan = {"prueba": {"luna16": [0], "lndb": [0]}, "validacion": {"luna16": [1]}}
    groups = split(studies, plan)
    assert [s.id for s in groups["prueba"]] == ["s0", "s3"]
    assert [s.id for s in groups["validacion"]] == ["s1"]
    assert [s.id for s in groups["entrenamiento"]] == ["s2", "s4"]
    twin = Study("s5", "luna16", "luna16/p0", 2, Path("s5.mhd"))  # mismo paciente que s0
    with pytest.raises(ValueError, match="Fuga"):
        split([*studies, twin], plan)


def test_hospital_needs_approval_and_a_hospital_computer(tmp_path, monkeypatch):
    labels = tmp_path / "etiquetas.csv"
    labels.write_text(
        "estudio,paciente,fold,ruta,x,y,z,diametro_mm\n"
        "e1,H001,0,/anonimizados/e1,10,20,30,6\n"
        "e2,H002,1,/anonimizados/e2,,,,\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DEEPLUNG_SITE", raising=False)
    with pytest.raises(PrivacyError, match="aval"):
        hospital(labels, None)
    with pytest.raises(PrivacyError, match="hospital"):
        hospital(labels, "Acta 12 de 2027")
    monkeypatch.setenv("DEEPLUNG_SITE", "hospital")
    studies = hospital(labels, "Acta 12 de 2027")
    assert [(s.id, s.patient, s.fold, len(s.nodules)) for s in studies] == [
        ("hospital-e1", "hospital/H001", 0, 1),
        ("hospital-e2", "hospital/H002", 1, 0),
    ]


def test_boxes_go_to_the_grid_and_back():
    grid = Grid(np.array([150.0, 100.0, -300.0]), np.array([-0.7, -0.7, 1.25]), (400, 400, 200))
    nodules = [(120.0, 80.0, -250.0, 8.0), (60.0, 20.0, -200.0, 4.5)]
    centers, sizes = boxes_to_world(boxes_in_grid(nodules, grid), grid)
    np.testing.assert_allclose(centers, np.array(nodules)[:, :3], atol=1e-9)
    np.testing.assert_allclose(sizes, [[8, 8, 8], [4.5, 4.5, 4.5]], atol=1e-9)


def test_positive_crops_keep_the_whole_nodule():
    image = np.full((100, 90, 50), -900, dtype=np.int16)
    boxes = np.array([[40.0, 40.0, 20.0, 50.0, 52.0, 28.0]])
    crops = sample_crops(image, boxes, (48, 48, 24), 40, np.random.default_rng(0), pos=1.0)
    for c in crops:
        assert c["image"].shape == (1, 48, 48, 24)
        (b,) = c["box"].numpy()
        np.testing.assert_allclose(b[3:] - b[:3], [10, 12, 8])  # sin cortar


def test_learning_rate_warms_up_then_steps_down():
    factors = [entrenar.lr_factor(e, warmup=10, step=160) for e in (0, 9, 10, 169, 170, 330)]
    assert factors == pytest.approx([0.1, 1.0, 1.0, 1.0, 0.1, 0.01])


def synthetic_cache(folder: Path, n: int) -> list[Study]:
    """Volúmenes de 64x64x32 con un nódulo brillante y sus metadatos, como los deja cache.py."""
    folder.mkdir()
    rng = np.random.default_rng(0)
    studies = []
    for i in range(n):
        hu = rng.normal(-850, 30, (64, 64, 32)).astype(np.int16)
        c = rng.integers(16, 48, 3) * [1, 1, 0.5]
        c = c.astype(int)
        hu[c[0] - 4 : c[0] + 4, c[1] - 4 : c[1] + 4, c[2] - 3 : c[2] + 3] = 60
        np.save(folder / f"s{i}.npy", hu)
        step = np.array([-0.703125, -0.703125, 1.25])
        start = np.array([0.0, 0.0, 0.0])
        world = start + c * step
        box = [*(c - [4, 4, 3]), *(c + [4, 4, 3])]
        s = Study(f"s{i}", "luna16", f"luna16/p{i}", 1 if i == 0 else 2, Path("x"))
        s.nodules = [(*world, 5.6)]
        meta = {
            "id": s.id,
            "start": start.tolist(),
            "step": step.tolist(),
            "shape": [64, 64, 32],
            "boxes": [list(map(float, box))],
            "nodules": [list(s.nodules[0])],
            "ignored": [],
        }
        (folder / f"s{i}.json").write_text(json.dumps(meta), encoding="utf-8")
        studies.append(s)
    return studies


def test_trains_validates_and_resumes_identically(tmp_path, monkeypatch):
    import torch

    studies = synthetic_cache(tmp_path / "cache", 3)
    monkeypatch.setattr(entrenar, "load_studies", lambda root, sources: studies)
    # En CPU, como en la integración continua: en CUDA una operación 3D no es determinista.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = {
        "cache": str(tmp_path / "cache"),
        "conjuntos": {"luna16": {}},
        "particion": {"prueba": {}, "validacion": {"luna16": [1]}},
        "red": "resnet10",
        "recorte": (32, 32, 16),
        "lote": 2,
        "pasos_por_epoca": 2,
        "calentamiento": 1,
        "validar_cada": 1,
        "ventana_validacion": (64, 64, 32),
    }
    straight = entrenar.Config(nombre="seguido", epocas=2, **base)
    entrenar.train(straight, tmp_path, tmp_path / "out", progress=False)

    cut = entrenar.Config(nombre="cortado", epocas=1, **base)
    entrenar.train(cut, tmp_path, tmp_path / "out", progress=False)
    with pytest.raises(SystemExit, match="reanudar"):
        entrenar.train(cut, tmp_path, tmp_path / "out", progress=False)
    resumed = entrenar.Config(nombre="cortado", epocas=2, **base)
    result = entrenar.train(resumed, tmp_path, tmp_path / "out", resume=True, progress=False)

    a = pd.read_csv(tmp_path / "out/seguido/history.csv")
    b = pd.read_csv(tmp_path / "out/cortado/history.csv")
    cols = ["epoch", "train_loss", "lr", "val_cpm"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert result["estudios"] == {"entrenamiento": 2, "validacion": 1, "prueba": 0}
    split_file = json.loads((tmp_path / "out/cortado/particion.json").read_text())
    assert split_file["validacion"] == ["s0"]
    for name in ("mejor.pt", "ultimo.pt", "metrics.json"):
        assert (tmp_path / "out/cortado" / name).exists()

    # mejor.pt tiene el formato de los pesos del bundle: lo carga la inferencia normal
    from deeplung.detect import load_pretrained

    detector = load_pretrained(
        tmp_path / "out/cortado/mejor.pt", torch.device("cpu"), (64, 64, 32), "resnet10"
    )
    assert detector.network.training is False


def test_validating_every_few_epochs_and_guarding_resumes(tmp_path, monkeypatch):
    import torch

    studies = synthetic_cache(tmp_path / "cache", 3)
    monkeypatch.setattr(entrenar, "load_studies", lambda root, sources: studies)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = {
        "nombre": "cada2",
        "cache": str(tmp_path / "cache"),
        "conjuntos": {"luna16": {}},
        "particion": {"prueba": {}, "validacion": {"luna16": [1]}},
        "red": "resnet10",
        "recorte": (32, 32, 16),
        "lote": 1,
        "pasos_por_epoca": 1,
        "calentamiento": 1,
        "validar_cada": 2,
        "ventana_validacion": (64, 64, 32),
    }
    out = tmp_path / "out"
    # Una carpeta sin ultimo.pt (falló antes de la primera época) no impide empezar
    (out / "cada2").mkdir(parents=True)
    entrenar.train(entrenar.Config(epocas=3, **base), tmp_path, out, progress=False)
    history = pd.read_csv(out / "cada2/history.csv")
    assert history["val_cpm"].notna().tolist() == [False, True, True]  # épocas 2 y 3 (última)

    # Reanudar con otra configuración se rechaza; alargar las épocas sí se permite
    changed = entrenar.Config(epocas=4, **{**base, "lote": 2})
    with pytest.raises(SystemExit, match="lote"):
        entrenar.train(changed, tmp_path, out, resume=True, progress=False)
    entrenar.train(entrenar.Config(epocas=4, **base), tmp_path, out, resume=True, progress=False)
    assert len(pd.read_csv(out / "cada2/history.csv")) == 4

    # Una validación sin nódulos se detecta antes de entrenar, no al final de la época
    empty = synthetic_cache(tmp_path / "vacio", 2)
    meta = json.loads((tmp_path / "vacio/s0.json").read_text())
    (tmp_path / "vacio/s0.json").write_text(json.dumps({**meta, "boxes": [], "nodules": []}))
    monkeypatch.setattr(entrenar, "load_studies", lambda root, sources: empty)
    no_nodules = entrenar.Config(**{**base, "nombre": "vacio", "cache": str(tmp_path / "vacio")})
    with pytest.raises(SystemExit, match="no tiene nódulos"):
        entrenar.train(no_nodules, tmp_path, out, progress=False)


def test_hospital_rows_of_one_study_must_agree(tmp_path, monkeypatch):
    labels = tmp_path / "etiquetas.csv"
    labels.write_text(
        "estudio,paciente,fold,ruta,x,y,z,diametro_mm\n"
        "e1,H001,0,/anonimizados/e1,10,20,30,6\n"
        "e1,H002,1,/anonimizados/e1,40,20,30,5\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DEEPLUNG_SITE", "hospital")
    with pytest.raises(ValueError, match="datos distintos"):
        hospital(labels, "Acta 12 de 2027")


def test_rng_state_is_moved_to_the_cpu_before_restoring():
    """En la GPU, el punto de control trae los estados en otro dispositivo: van a la CPU."""
    import torch

    from deeplung.detection import entrenar

    class OtherDevice:
        """Imita un tensor cargado en la GPU: torch.set_rng_state lo rechaza sin .cpu()."""

        def __init__(self, tensor):
            self.tensor = tensor

        def cpu(self):
            return self.tensor

    state = entrenar.rng_state()
    expected = torch.rand(3)
    state["torch"] = OtherDevice(state["torch"])
    state["cuda"] = []
    entrenar.set_rng_state(state)
    assert torch.equal(torch.rand(3), expected)
