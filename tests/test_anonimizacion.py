"""Verificación de DICOM anonimizados: qué aprueba, qué rechaza y que nunca muestra valores."""

import json
import sys
from pathlib import Path

import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid  # noqa: E402

from deeplung.data.privacy import audit_dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verificar_anonimizacion as verify  # noqa: E402

ROOT = "1.2.826.0.1.3680043.8.498."  # raíz del anonimizador en estas pruebas
HOSPITAL = "1.2.840.113619.2.55.3."  # raíz original de un tomógrafo, que debe desaparecer


def make_file(folder: Path, name: str, series_uid: str, **fields) -> Path:
    """Un corte de TC sin píxeles, ya anonimizado, salvo lo que cambien los argumentos."""
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid(prefix=ROOT)
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, ds.file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid(prefix=ROOT)
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = generate_uid(prefix=ROOT)
    ds.Modality, ds.ImageType = "CT", ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.PatientIdentityRemoved, ds.PatientSex, ds.PatientAge = "YES", "F", "061Y"
    for key, value in fields.items():
        setattr(ds, key, value)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    ds.save_as(path, enforce_file_format=True)
    return path


def test_a_clean_series_is_approved(tmp_path):
    series = generate_uid(prefix=ROOT)
    for k in range(3):
        make_file(tmp_path / "estudio", f"{k}.dcm", series)
    (tmp_path / "estudio" / "LEAME.txt").write_text("no soy DICOM")
    result = verify.audit_folder(tmp_path, [ROOT])
    assert result["archivos_dicom"] == 3 and result["archivos_no_dicom"] == 1
    assert result["aprobadas"] == 1
    assert result["series"][0]["avisos"] == {}


def test_problems_are_reported_by_name_and_count_never_by_value(tmp_path, capsys):
    series = generate_uid(prefix=ROOT)
    original_frame = HOSPITAL + "1234.5678"
    make_file(tmp_path, "a.dcm", series, PatientName="Perez^Juan")
    make_file(tmp_path, "b.dcm", series, FrameOfReferenceUID=original_frame)
    make_file(tmp_path, "c.dcm", series, ImageType=["ORIGINAL", "PRIMARY", "LOCALIZER"])
    private = make_file(tmp_path, "d.dcm", series, SeriesDescription="Tórax Juan Perez")
    ds = pydicom.dcmread(private)
    ds.add_new(0x00091010, "LO", "dato del fabricante")
    ds.save_as(private)

    result = verify.audit_folder(tmp_path, [ROOT])
    row = result["series"][0]
    assert not row["aprobada"]
    assert row["identidad"] == {"PatientName": 1, "PrivateTag": 1}
    assert row["uid"] == {"FrameOfReferenceUID": 1}
    assert row["serie"] == {"localizador": 1}
    assert row["avisos"] == {"texto libre: SeriesDescription": 1}

    verify.print_report(result, show_paths=False)
    text = capsys.readouterr().out + json.dumps(result)
    assert "Serie 1 (4 archivos): RECHAZADA" in text
    for secret in ("Perez", "Juan", original_frame, series, "fabricante"):
        assert secret not in text


@pytest.mark.parametrize(
    ("value", "accepted"),
    [
        ("DL-P0001", True),
        ("DL-P123456", True),
        ("DL-P0001 Juan", False),
        ("1110456789", False),
        ("DL-P01", False),
    ],
)
def test_only_the_protocol_patient_code_is_accepted(tmp_path, value, accepted):
    """El protocolo pone el código DL-P0001 en PatientID y PatientName; nada más pasa."""
    path = make_file(
        tmp_path, "x.dcm", generate_uid(prefix=ROOT), PatientID=value, PatientName=value
    )
    found = audit_dataset(pydicom.dcmread(path), [ROOT])["identidad"]
    assert (found == []) is accepted, found


def test_a_root_that_only_starts_the_same_is_not_accepted():
    ds = Dataset()
    ds.StudyInstanceUID = "1.2.34.5"
    ds.SeriesInstanceUID = "1.2.3.4"
    assert audit_dataset(ds, ["1.2.3"])["uid"] == ["StudyInstanceUID"]


def test_secondary_captures_and_missing_mark_are_flagged():
    ds = Dataset()
    ds.Modality = "OT"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"  # captura secundaria: UID de la norma, se acepta
    found = audit_dataset(ds, [ROOT])
    assert found["serie"] == ["no es TC", "captura secundaria"]
    assert found["uid"] == []
    assert found["avisos"] == ["sin PatientIdentityRemoved=YES"]


def test_the_script_exits_with_1_when_a_series_is_rejected(tmp_path, monkeypatch):
    clean, dirty = tmp_path / "limpia", tmp_path / "sucia"
    make_file(clean, "a.dcm", generate_uid(prefix=ROOT))
    make_file(dirty, "a.dcm", generate_uid(prefix=HOSPITAL))  # SeriesInstanceUID original
    report = tmp_path / "actas" / "verificacion.json"

    monkeypatch.setattr(sys, "argv", ["v", str(clean), "--raiz", ROOT, "--informe", str(report)])
    with pytest.raises(SystemExit) as done:
        verify.main()
    assert done.value.code == 0
    saved = json.loads(report.read_text("utf-8"))
    assert saved["aprobadas"] == 1 and "carpeta" not in saved["series"][0]

    monkeypatch.setattr(sys, "argv", ["v", str(dirty), "--raiz", ROOT])
    with pytest.raises(SystemExit) as done:
        verify.main()
    assert done.value.code == 1
