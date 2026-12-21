import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from deeplung.data.annotations import load_lndb, load_luna
from deeplung.data.privacy import (
    PUBLIC,
    DataPolicy,
    PrivacyError,
    remaining_identifiers,
    require_allowed,
    require_deidentified,
)
from deeplung.data.splits import assert_disjoint, load_lndb_folds, patient_folds


class CsvTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_luna(self):
        ann = self.write("a.csv", "seriesuid,coordX,coordY,coordZ,diameter_mm\ns1,1,2,3,6\n")
        cand = self.write(
            "c.csv", "seriesuid,coordX,coordY,coordZ,class\ns1,1,2,3,1\ns1,9,9,9,0\ns2,8,8,8,0\n"
        )
        findings = load_luna(ann, cand, n_negatives=2)
        self.assertEqual([f.is_nodule for f in findings], [True, False, False])
        self.assertEqual(findings[0].xyz, (1, 2, 3))
        self.assertIsNone(findings[1].diameter_mm)

    def test_lndb(self):
        path = self.write(
            "n.csv",
            "LNDbID,RadID,x,y,z,AgrLevel,Nodule,Volume\n"
            '7,"1,2",1,2,3,2,1,113.0973355\n8,1,1,2,3,0,0,14.137\n',
        )
        nodule, other = load_lndb(path)
        self.assertEqual(nodule.series_id, "LNDb-0007")
        self.assertAlmostEqual(nodule.diameter_mm, 6.0, places=5)
        self.assertIsNone(other.diameter_mm)

    def test_lndb_folds(self):
        ok = self.write("f.csv", "Fold0,Fold1\n3,4\n5,\n")
        self.assertEqual(load_lndb_folds(ok), {"LNDb-0003": 0, "LNDb-0004": 1, "LNDb-0005": 0})
        with self.assertRaises(ValueError):
            load_lndb_folds(self.write("g.csv", "Fold0,Fold1\n3,3\n"))


class SplitTest(unittest.TestCase):
    def test_balanced_and_deterministic(self):
        counts = {f"p{i}": i % 4 for i in range(100)}
        folds = patient_folds(counts, 5)
        self.assertEqual(set(folds), set(counts))
        self.assertEqual(folds, patient_folds(dict(reversed(counts.items())), 5))
        self.assertNotEqual(folds, patient_folds(counts, 5, seed=1))
        nodules = [sum(counts[p] for p in folds if folds[p] == k) for k in range(5)]
        patients = [list(folds.values()).count(k) for k in range(5)]
        self.assertLessEqual(max(nodules) - min(nodules), 3)
        self.assertLessEqual(max(patients) - min(patients), 1)

    def test_detects_leak_without_showing_ids(self):
        assert_disjoint(train=["a", "a"], test=["b"])
        with self.assertRaises(ValueError) as error:
            assert_disjoint(train=["secreto", "b"], test=["secreto"])
        self.assertNotIn("secreto", str(error.exception))


def element(keyword, value, private=False):
    return SimpleNamespace(keyword=keyword, value=value, tag=SimpleNamespace(is_private=private))


def dicom(*elements):
    return SimpleNamespace(iterall=lambda: iter(elements))


class PrivacyTest(unittest.TestCase):
    def test_clinical_data_denied_by_default(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("DEEPLUNG_SITE", None)
            require_allowed(PUBLIC["luna16"])
            with self.assertRaises(PrivacyError):
                require_allowed(DataPolicy("clinico", True, "acta-1"))
            os.environ["DEEPLUNG_SITE"] = "hospital"
            require_allowed(DataPolicy("clinico", True, "acta-1"))
            with self.assertRaises(PrivacyError):
                require_allowed(DataPolicy("clinico", True, " "))

    def test_identifiers(self):
        clean = dicom(
            element("PatientName", ""),
            element("Modality", "CT"),
            element("BurnedInAnnotation", "NO"),
        )
        self.assertEqual(remaining_identifiers(clean), [])
        require_deidentified(clean)
        dirty = dicom(
            element("PatientName", "Nombre Ficticio"),
            element("", b"x", private=True),
            element("BurnedInAnnotation", "YES"),
        )
        with self.assertRaises(PrivacyError) as error:
            require_deidentified(dirty)
        message = str(error.exception)
        for field in ("PatientName", "PrivateTag", "BurnedInAnnotation"):
            self.assertIn(field, message)
        self.assertNotIn("Ficticio", message)


if __name__ == "__main__":
    unittest.main()
