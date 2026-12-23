import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from deeplung.data.cubes import augment, load_cubes
from deeplung.models.resnet3d import PreActResNet3d
from deeplung.train import Config, assign_folds, run


def write_cubes(root: Path, n_patients=20, size=12):
    """Cubos sintéticos: los nódulos tienen una esfera densa en el centro."""
    folder = root / "lndb"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    grid = np.indices((size,) * 3) - (size - 1) / 2
    ball = np.linalg.norm(grid, axis=0) < 3
    with open(folder / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "position", "patient_id", "is_nodule"])
        for p in range(n_patients):
            stack = rng.normal(-850, 40, (4, size, size, size))
            for i in range(4):
                if i % 2:
                    stack[i][ball] = 0
                writer.writerow([f"p{p}.npy", i, f"p{p}", i % 2])
            np.save(folder / f"p{p}.npy", stack.astype(np.int16))


class ModelTest(unittest.TestCase):
    def test_same_parameters_as_thesis(self):
        # Conteos que imprimió Keras en los notebooks, con dos salidas.
        for blocks, expected in ((3, 1_961_474), (18, 11_657_954)):
            model = PreActResNet3d(blocks, n_outputs=2)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)

    def test_output_shape(self):
        model = PreActResNet3d(1).eval()
        for size in (16, 24):
            self.assertEqual(model(torch.zeros(2, 1, size, size, size)).shape, (2, 1))


class AugmentTest(unittest.TestCase):
    def test_only_rearranges_voxels(self):
        x = torch.arange(2 * 6**3, dtype=torch.float32).reshape(2, 1, 6, 6, 6)
        out = augment(x, 6, torch.Generator().manual_seed(1))
        self.assertFalse(torch.equal(out, x))
        torch.testing.assert_close(out.flatten(1).sort().values, x.flatten(1))

    def test_crop_and_repeatability(self):
        x = torch.rand(4, 1, 8, 8, 8)
        a, b = (augment(x, 5, torch.Generator().manual_seed(3)) for _ in range(2))
        self.assertEqual(a.shape, (4, 1, 5, 5, 5))
        self.assertTrue(torch.equal(a, b))


class TrainTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_cubes(self.root / "cubes")

    def config(self, **changes):
        base = dict(
            name="x",
            model="resnet29",
            cubes=str(self.root / "cubes"),
            datasets=["lndb"],
            split="patient",
            size=8,
            n_folds=3,
            batch_size=8,
            max_epochs=4,
            augment=True,
            jitter=1,
        )
        return Config(**{**base, **changes})

    def test_patient_split_has_no_overlap(self):
        cubes = load_cubes(self.root / "cubes", ["lndb"], 10)
        for split, shared in (("patient", False), ("cube", True)):
            folds = assign_folds(cubes, self.config(split=split))
            overlap = set(cubes.patients[folds == 0]) & set(cubes.patients[folds != 0])
            self.assertEqual(bool(overlap), shared)

    def test_learns_and_repeats(self):
        first = run(self.config(), self.root / "a", show_progress=True)
        second = run(self.config(), self.root / "b", show_progress=False)
        self.assertGreater(first["all"]["auc"], 0.9)
        self.assertEqual(first["patients_shared_between_folds"], 0)
        self.assertEqual(first["fold_auc"], second["fold_auc"])
        self.assertTrue((self.root / "a/x/fold2/best.pt").exists())


if __name__ == "__main__":
    unittest.main()


def test_summary_accepts_a_dataset_with_only_negatives(tmp_path):
    """Los negativos difíciles solo tienen negativos: el resumen no debe fallar por eso."""
    import json

    import pandas as pd

    from deeplung.train import summarize_folder

    rows = []
    for i in range(40):
        rows.append([f"luna16/p{i}", "luna16", (i // 2) % 4, i % 2, 0.9 if i % 2 else 0.1])
    for i in range(10):
        rows.append([f"luna16/p{i}", "luna16_dificiles", i % 4, 0, 0.7 if i < 3 else 0.2])
    pd.DataFrame(rows, columns=["patient", "dataset", "fold", "is_nodule", "score"]).to_csv(
        tmp_path / "predictions.csv", index=False
    )
    result = summarize_folder(tmp_path)
    hard = result["by_dataset"]["luna16_dificiles"]
    assert hard == {
        "n": 10,
        "nodules": 0,
        "accuracy": 0.7,
        "specificity": 0.7,
        "mean_score": hard["mean_score"],
    }
    assert result["by_dataset"]["luna16"]["auc"] == 1.0
    assert json.loads((tmp_path / "metrics.json").read_text())["all"]["n"] == 50
