"""Perfil de CTP, su configuración y la tabla de prueba: que cumplan el protocolo sin correr CTP."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.datadict import keyword_for_tag  # noqa: E402
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid  # noqa: E402

from deeplung.data.privacy import IDENTIFYING_KEYWORDS, PUBLIC_DICOM_ROOTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tabla_ctp_prueba as tabla  # noqa: E402

CTP = ROOT / "docker" / "ctp"

# El perfil y la configuración de CTP son archivos del repositorio, no de la imagen del proyecto:
# dentro del contenedor de pruebas no están y esas pruebas se saltan (la integración continua
# las corre fuera del contenedor y construye la imagen de CTP aparte).
needs_ctp_files = pytest.mark.skipif(
    not (CTP / "config.xml").exists() or not (ROOT / "docker-compose.yml").exists(),
    reason="sin docker/ctp ni docker-compose.yml (por ejemplo, dentro de la imagen)",
)


def rules() -> dict[str, str]:
    """Palabra clave DICOM de cada regla <e> del perfil y su script."""
    script = ET.parse(CTP / "deeplung-anonimizador.script").getroot()
    found = {}
    for e in script.iter("e"):
        assert e.get("en") == "T", f"regla desactivada: {e.get('n')}"
        found[keyword_for_tag(int(e.get("t"), 16)) or e.get("n")] = (e.text or "").strip()
    return found


@needs_ctp_files
def test_the_profile_is_a_white_list_that_drops_private_groups():
    script = ET.parse(CTP / "deeplung-anonimizador.script").getroot()
    removes = {r.get("t"): r.get("en") for r in script.iter("r")}
    assert removes["unspecifiedelements"] == "T" and removes["privategroups"] == "T"
    assert not [k for k in script.iter("k") if k.get("en") == "T"], "no conserva grupos enteros"


@needs_ctp_files
def test_identity_comes_from_the_custodian_table_and_the_rest_is_emptied():
    found = rules()
    assert "@lookup" in found["PatientName"] and "@lookup" in found["PatientID"]
    assert found["PatientIdentityRemoved"] == "@always()YES"
    kept = {k for k, v in found.items() if "@keep()" in v or "@contents" in v}
    assert not kept & (IDENTIFYING_KEYWORDS - {"PatientName", "PatientID"})
    for keyword in IDENTIFYING_KEYWORDS & found.keys() - {"PatientName", "PatientID"}:
        assert found[keyword] == "@empty()", keyword


@needs_ctp_files
def test_every_instance_uid_is_regenerated():
    found = rules()
    for keyword in (
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "FrameOfReferenceUID",
    ):
        assert found[keyword].startswith("@hashuid(@UIDROOT,"), keyword
    assert found["SOPClassUID"] == "@keep()"  # la clase de imagen no identifica a nadie


@needs_ctp_files
def test_the_configuration_matches_the_node_of_the_chain():
    config = ET.parse(CTP / "config.xml").getroot()
    stages = {s.get("class").rsplit(".", 1)[1]: s for s in config.iter() if s.get("class")}
    assert [a.get("callingAET") for a in stages["DicomImportService"].iter("accept")] == [
        "PACS_SIMULADO"
    ]
    anonymizer = stages["DicomAnonymizer"]
    assert anonymizer.get("script") == "scripts/deeplung-anonimizador.script"
    assert anonymizer.get("lookupTable") and anonymizer.get("quarantine")
    url = stages["DicomExportService"].get("url")
    assert url == "dicom://DEEPLUNG:CTP_DEEPLUNG@nodo_cadena:11112"
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert '"--permitidos", "CTP_DEEPLUNG"' in compose


def series(folder: Path, root: str, patient: str) -> Path:
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, ds.file_meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = generate_uid(prefix=root)
    ds.PatientID = patient
    folder.mkdir(parents=True)
    ds.save_as(folder / "1.dcm", enforce_file_format=True)
    return folder


def test_the_test_table_gives_one_code_per_patient(tmp_path):
    lidc = next(iter(PUBLIC_DICOM_ROOTS))
    folders = [
        series(tmp_path / "a", lidc, "LIDC-IDRI-0001"),
        series(tmp_path / "b", lidc, "LIDC-IDRI-0002"),
        series(tmp_path / "c", lidc, "LIDC-IDRI-0001"),
    ]
    out = tmp_path / "tabla.properties"
    assert tabla.main([*map(str, folders), "--salida", str(out)]) == 0
    assert out.read_text(encoding="ascii").splitlines() == [
        "ptid/LIDC-IDRI-0001 = DL-P0001",
        "ptid/LIDC-IDRI-0002 = DL-P0002",
    ]


def test_the_test_table_refuses_series_that_are_not_public(tmp_path):
    folder = series(tmp_path / "h", "1.2.840.113619.2.55.3.", "1110456789")
    with pytest.raises(SystemExit, match="no es una serie pública"):
        tabla.build_table([folder])
