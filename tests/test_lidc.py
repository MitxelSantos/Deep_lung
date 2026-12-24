"""Descarga de LIDC-IDRI y comparación DICOM contra mhd, sin red ni datos reales."""

import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from comparar_dicom import compare_runs, compare_volumes  # noqa: E402
from descargar_lidc import extract_dicom, is_complete  # noqa: E402
from evaluar_detector import FIELDS  # noqa: E402

from deeplung.data.volume import Volume  # noqa: E402


def test_zip_from_internet_cannot_write_outside_the_folder(tmp_path):
    archive = tmp_path / "serie.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("serie/000001.dcm", b"a")
        zf.writestr("../../fuera.dcm", b"b")
        zf.writestr("LICENSE", b"c")
        zf.writestr(".oculto.dcm", b"d")
    folder = tmp_path / "salida"
    assert extract_dicom(archive, folder) == 2
    assert sorted(p.name for p in folder.iterdir()) == ["000001.dcm", "fuera.dcm"]
    assert not (tmp_path.parent / "fuera.dcm").exists()


def test_a_series_counts_as_complete_only_with_its_marker_and_files(tmp_path):
    folder = tmp_path / "uid"
    folder.mkdir()
    (folder / "1.dcm").write_bytes(b"x")
    assert not is_complete(folder, 1)  # sin marcador: quedó a medias
    (folder / ".completa.json").write_text('{"archivos": 1}', encoding="utf-8")
    assert is_complete(folder, 1)
    assert not is_complete(folder, 2)  # TCIA dice que faltan archivos


def volume(array, origin=(0.0, 0.0, 0.0)):
    return Volume(array, np.array(origin), np.array([0.7, 0.7, 2.5]), np.eye(3))


def test_identical_volumes_and_a_changed_voxel():
    a = np.full((4, 3, 3), -1000, dtype=np.int16)
    b = a.copy()
    same = compare_volumes(volume(a), volume(b))
    assert same["misma_forma"] and same["misma_orientacion"]
    assert same["dif_hu_max"] == 0 and same["voxeles_distintos"] == 0
    b[2, 1, 1] = 40
    changed = compare_volumes(volume(a), volume(b, origin=(0.0, 0.0, 0.5)))
    assert changed["dif_hu_max"] == 1040 and changed["voxeles_distintos"] == 1
    assert changed["dif_origen_mm"] == 0.5


def test_runs_are_compared_regardless_of_the_output_order(tmp_path):
    rows = {
        "a": ["u1,10,20,30,5,5,5,0.9", "u1,-4,8,15,5,5,5,0.4", "u2,1,1,1,5,5,5,0.7"],
        "b": ["u2,1,1,1.002,5,5,5,0.7", "u1,-4,8,15,5,5,5,0.4", "u1,10,20,30,5,5,5,0.9"],
    }
    for name, lines in rows.items():
        (tmp_path / name).mkdir()
        text = ",".join(FIELDS) + "\n" + "\n".join(lines) + "\n"
        (tmp_path / name / "detections.csv").write_text(text, encoding="utf-8")
    result = compare_runs(tmp_path / "a", tmp_path / "b")
    assert result["estudios_en_ambas"] == 2 and result["mismo_numero_de_detecciones"] == 2
    assert result["estudios_identicos"] == 2
    assert abs(result["max_dif_posicion_mm"] - 0.002) < 1e-9
