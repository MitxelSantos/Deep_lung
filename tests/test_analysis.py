"""Análisis de un estudio nuevo: corrección, carga de archivos subidos y página del panel."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deeplung import analysis

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from calibrar_desplazamiento import apply  # noqa: E402

DETECTIONS = pd.DataFrame(
    {
        "coordX": [10.0, -5.0],
        "coordY": [20.0, 0.0],
        "coordZ": [-30.0, 5.0],
        "sizeX": [6.0, 12.0],
        "sizeY": [6.0, 12.0],
        "sizeZ": [5.0, 9.0],
        "probability": [0.9, 0.6],
    }
)


class Upload:
    """Imita un archivo de st.file_uploader."""

    def __init__(self, name: str, data: bytes):
        self.name, self._data, self.size = name, data, len(data)

    def getvalue(self) -> bytes:
        return self._data


def mhd_text(data_file: str) -> bytes:
    return (
        "NDims = 3\nDimSize = 4 4 2\nElementType = MET_SHORT\nElementSpacing = 1 1 2\n"
        "Offset = 0 0 0\nTransformMatrix = 1 0 0 0 1 0 0 0 1\n"
        f"ElementDataFile = {data_file}\n"
    ).encode()


def test_saved_correction_matches_the_calibration_script():
    model = analysis.load_correction()
    assert model is not None and model["pares"] == 50
    pd.testing.assert_frame_equal(
        analysis.apply_correction(DETECTIONS, model), apply(DETECTIONS, model)
    )


def test_correction_moves_left_back_and_down_in_lps():
    # El sesgo va hacia +x y +y RAS, que en LPS son -x y -y: corregir suma en x e y
    model = {a: {"pendiente": 0.0, "constante": 1.0} for a in "xyz"}
    fixed = analysis.apply_correction(DETECTIONS, model)
    assert (fixed["coordX"] - DETECTIONS["coordX"]).tolist() == [1.0, 1.0]
    assert (fixed["coordY"] - DETECTIONS["coordY"]).tolist() == [1.0, 1.0]
    assert (fixed["coordZ"] - DETECTIONS["coordZ"]).tolist() == [-1.0, -1.0]


def test_uploaded_study_is_read_into_memory():
    array = np.arange(32, dtype=np.int16).reshape(2, 4, 4)
    volume = analysis.volume_from_uploads(
        [Upload("caso.mhd", mhd_text("caso.raw")), Upload("caso.raw", array.tobytes())]
    )
    assert not isinstance(volume.array, np.memmap)  # no depende de un archivo en disco
    assert np.array_equal(volume.array, array)
    assert volume.spacing.tolist() == [1, 1, 2]


@pytest.mark.parametrize("data_file", ["../../secreto.raw", "C:/otro.raw", "falta.raw"])
def test_uploaded_header_cannot_point_elsewhere(data_file):
    with pytest.raises(ValueError, match="súbelo junto"):
        analysis.volume_from_uploads(
            [Upload("caso.mhd", mhd_text(data_file)), Upload("caso.raw", b"\0" * 64)]
        )


def test_needs_exactly_one_header():
    with pytest.raises(ValueError, match="exactamente un archivo .mhd"):
        analysis.volume_from_uploads([Upload("caso.raw", b"")])


def test_marks_are_numbered_candidates():
    marks = analysis.detection_marks(DETECTIONS)
    assert [m["text"] for m in marks] == ["1: 0.90", "2: 0.60"]
    assert {m["status"] for m in marks} == {"candidato"}


def test_uploads_with_same_names_and_sizes_are_told_apart():
    """Dos exportaciones con los mismos nombres y tamaños no deben confundirse en el panel."""
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

    from deeplung.analysis import upload_digest as digest_of

    def upload(file_id, data):
        return UploadedFile(
            UploadedFileRec(file_id, "IM-0001-0001.dcm", "application/dicom", data), None
        )

    a = [upload("1", b"paciente A" + bytes(100))]
    b = [upload("2", b"paciente B" + bytes(100))]
    assert digest_of(a) != digest_of(b)
    assert digest_of(a) == digest_of([upload("1", b"paciente A" + bytes(100))])


def test_a_running_training_counts_as_busy(tmp_path):
    from deeplung.analysis import training_busy

    assert training_busy(tmp_path) is None
    fold = tmp_path / "runs/resnet29_x/fold2"
    fold.mkdir(parents=True)
    (fold / "history.csv").write_text("epoch\n1\n")
    assert training_busy(tmp_path) == "resnet29_x"
    (tmp_path / "runs/resnet29_x/metrics.json").write_text("{}")  # terminó
    assert training_busy(tmp_path) is None
    det = tmp_path / "detector_entrenado/retinanet_y"
    det.mkdir(parents=True)
    (det / "history.csv").write_text("epoch\n1\n")
    assert training_busy(tmp_path) == "retinanet_y"
