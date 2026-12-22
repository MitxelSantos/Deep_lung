import unittest

import numpy as np

from deeplung.evaluate import (
    ScanResult,
    auc_interval,
    cpm,
    cpm_interval,
    froc,
    match_scan,
    roc_auc,
    sensitivity_specificity,
)


def result(n, tp, fp):
    return ScanResult(n, np.array(tp, float), np.array(fp, float))


class MatchTest(unittest.TestCase):
    def test_luna_rule(self):
        # Dos detecciones en el nódulo, una ignorada, una en el borde exacto y una lejana.
        r = match_scan(
            [[0, 0, 0], [1, 0, 0], [50, 0, 0], [3, 0, 0], [90, 0, 0]],
            [0.4, 0.9, 0.8, 0.7, 0.2],
            [[0, 0, 0], [20, 0, 0]],
            [6, 6],
            ignore_xyz=[[50, 0, 0]],
            ignore_diameters=[4],
        )
        self.assertEqual(r.n_nodules, 2)
        self.assertEqual(r.tp_scores.tolist(), [0.9])
        self.assertEqual(sorted(r.fp_scores.tolist()), [0.2, 0.7])

    def test_empty(self):
        r = match_scan([], [], [], [])
        self.assertEqual((r.n_nodules, len(r.tp_scores), len(r.fp_scores)), (0, 0, 0))
        self.assertEqual(match_scan([], [], [[0, 0, 0]], [5]).n_nodules, 1)

    def test_keeps_top_detections_like_official_script(self):
        # 102 detecciones lejanas: se conservan las 100 de mayor puntaje.
        far = [[100.0 + i, 0, 0] for i in range(102)]
        scores = np.arange(102) / 102
        r = match_scan(far, scores, [[0, 0, 0]], [6])
        self.assertEqual(len(r.fp_scores), 100)
        self.assertEqual(r.fp_scores.min(), scores[2])
        # Los empates en el límite se descartan todos.
        tied = match_scan(far[:3], [0.9, 0.5, 0.5], [], [], max_detections=2)
        self.assertEqual(tied.fp_scores.tolist(), [0.9])
        self.assertEqual(len(match_scan(far, scores, [], [], max_detections=None).fp_scores), 102)

    def test_negative_ignore_diameter_means_10mm(self):
        r = match_scan([[4.9, 0, 0], [5.1, 0, 0]], [0.5, 0.6], [], [], [[0, 0, 0]], [-1])
        self.assertEqual(r.fp_scores.tolist(), [0.6])

    def test_rejects_nan(self):
        with self.assertRaises(ValueError):
            match_scan([[0, 0, 0]], [np.nan], [], [])


class FrocTest(unittest.TestCase):
    def test_known_curve(self):
        # Umbrales: 0.9 (TP), 0.8 (FP), 0.7 (TP), 0.6 (FP); 2 estudios y 4 nódulos.
        scans = [result(3, [0.9, 0.7], [0.8]), result(1, [], [0.6])]
        np.testing.assert_allclose(froc(scans, [0, 0.5, 1, 8]), [0.25, 0.5, 0.5, 0.5])

    def test_vertical_step_is_not_interpolated_early(self):
        # 4 estudios y 2 nódulos. Umbrales: 0.95 (TP), 0.9 (FP), 0.8 (TP).
        # La sensibilidad pasa de 0.5 a 1 con 0.25 FP por estudio, en vertical; en 0.125 sigue
        # en 0.5. Así lo da el script oficial de LUNA16 (antes aquí salía 0.75).
        scans = [result(2, [0.95, 0.8], [0.9])] + [result(0, [], []) for _ in range(3)]
        np.testing.assert_allclose(froc(scans, [0.125, 0.25, 8]), [0.5, 1.0, 1.0])

    def test_perfect_and_blind(self):
        self.assertEqual(cpm([result(2, [0.9, 0.8], [])]), 1.0)
        self.assertEqual(cpm([result(2, [], [0.5])]), 0.0)
        self.assertEqual(cpm([result(2, [], [])]), 0.0)

    def test_ties_are_not_optimistic(self):
        # Con el mismo puntaje no se puede tener el acierto sin sus falsos positivos.
        self.assertAlmostEqual(froc([result(1, [0.5], [0.5, 0.5])], [1.0])[0], 0.5)

    def test_interval(self):
        rng = np.random.default_rng(0)
        groups = {
            str(i): [result(1, [0.9] if rng.random() < 0.7 else [], [0.5])] for i in range(60)
        }
        low, high = cpm_interval(groups, n_boot=200)
        self.assertTrue(low < cpm([s for g in groups.values() for s in g]) < high)


class ClassificationTest(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertEqual(roc_auc([1, 0], [0.5, 0.5]), 0.5)
        self.assertEqual(roc_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]), 0.75)

    def test_auc_interval(self):
        rng = np.random.default_rng(0)
        y = np.tile([True, False], 100)
        scores = y + rng.normal(size=200)
        low, high = auc_interval(y, scores, np.repeat(np.arange(50), 4), n_boot=200)
        self.assertTrue(low < roc_auc(y, scores) < high)

    def test_positive_is_nodule(self):
        scores = [0.9, 0.1, 0.2, 0.3, 0.1, 0.8]
        self.assertEqual(sensitivity_specificity([1, 1, 0, 0, 0, 0], scores, 0.5), (0.5, 0.75))


if __name__ == "__main__":
    unittest.main()
