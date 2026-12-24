"""Lectura de series DICOM sintéticas: orden de cortes, HU, coordenadas y privacidad."""

import io

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid  # noqa: E402

from deeplung import analysis  # noqa: E402
from deeplung.data import dicom, privacy  # noqa: E402

CENTER = np.array([-20.0, 35.0, -100.0])  # nódulo en mm, LPS


def make_slice(k, series_uid, origin, spacing=(0.8, 0.7), step=2.0, patient=None):
    """Corte axial k de 32x40 con -1000 HU y una esfera de 6 mm en CENTER."""
    rows, cols = 32, 40
    z = origin[2] + k * step
    ys = origin[1] + np.arange(rows) * spacing[0]
    xs = origin[0] + np.arange(cols) * spacing[1]
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    hu = np.full((rows, cols), -1000.0)
    hu[(xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 + (z - CENTER[2]) ** 2 <= 9] = 60
    stored = np.rint((hu + 1024) / 1.0).astype(np.uint16)  # pendiente 1, intercepto -1024

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, ds.file_meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.SeriesDescription = "CT", series_uid, "Tórax"
    ds.ImagePositionPatient = [float(origin[0]), float(origin[1]), float(z)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = list(spacing)
    ds.Rows, ds.Columns = rows, cols
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.PixelData = stored.tobytes()
    if patient:
        ds.PatientName = patient
    buffer = io.BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    buffer.seek(0)
    buffer.name = f"corte{k}.dcm"
    return buffer


def series_files(n=20, patient=None, skip=None, uid=None):
    uid, origin = uid or generate_uid(), np.array([-40.0, 20.0, -120.0])
    files = [make_slice(k, uid, origin, patient=patient) for k in range(n) if k != skip]
    return files[::-1][::2] + files[::-1][1::2]  # desordenados a propósito


def test_reads_a_shuffled_series_in_world_coordinates():
    junk = io.BytesIO(b"no soy un DICOM")
    found = dicom.find_series([*series_files(), junk])
    assert len(found) == 1 and found[0].slices == 20 and not found[0].identifiers
    volume = dicom.read_series(found[0])
    assert volume.array.shape == (20, 32, 40)
    assert volume.spacing.tolist() == pytest.approx([0.7, 0.8, 2.0])
    assert volume.array.min() == -1000  # la pendiente y el intercepto dan HU
    # El nódulo está donde dicen sus coordenadas: el mismo sistema LPS que los .mhd
    assert volume.sample_cube(CENTER, 3, 1.0).mean() > 0
    assert volume.sample_cube(CENTER + [10, 0, 0], 3, 1.0).mean() < -900


def test_missing_slice_is_an_error():
    found = dicom.find_series(series_files(skip=7))
    with pytest.raises(ValueError, match="no es uniforme"):
        dicom.read_series(found[0])


def test_two_series_are_listed_apart():
    found = dicom.find_series(series_files(20) + series_files(18))
    assert [s.slices for s in found] == [20, 18]


def test_identified_study_is_blocked_outside_the_hospital(monkeypatch):
    found = dicom.find_series(series_files(patient="Perez^Juan"))
    assert found[0].identifiers == ("PatientName",)
    monkeypatch.delenv("DEEPLUNG_SITE", raising=False)
    message = analysis.dicom_blocked(found[0])
    assert message and "PatientName" in message and "Perez" not in message
    monkeypatch.setenv("DEEPLUNG_SITE", "hospital")
    assert analysis.dicom_blocked(found[0]) is None


def test_public_lidc_series_is_not_blocked_outside_the_hospital(monkeypatch):
    monkeypatch.delenv("DEEPLUNG_SITE", raising=False)
    lidc = generate_uid(prefix="1.3.6.1.4.1.14519.5.2.1.6279.6001.")
    found = dicom.find_series(series_files(patient="LIDC-IDRI-0001", uid=lidc))
    assert found[0].identifiers == ("PatientName",)  # el campo se sigue detectando
    assert privacy.public_dicom_source(found[0].uid) == "LIDC-IDRI (TCIA)"
    assert analysis.dicom_blocked(found[0]) is None
    # una raíz que solo empieza igual no cuenta como pública
    lookalike = generate_uid(prefix="1.3.6.1.4.1.14519.5.2.1.6279.60010.")
    other = dicom.find_series(series_files(patient="Perez^Juan", uid=lookalike))
    assert privacy.public_dicom_source(other[0].uid) is None
    assert analysis.dicom_blocked(other[0])


def test_read_folder_picks_the_requested_series(tmp_path):
    long, short = series_files(n=20), series_files(n=17)
    for k, buffer in enumerate(long + short):
        (tmp_path / f"{k:03d}.dcm").write_bytes(buffer.getvalue())
    short_uid = dicom.find_series(short)[0].uid
    assert dicom.read_folder(tmp_path).array.shape[0] == 20  # sin UID: la de más cortes
    assert dicom.read_folder(tmp_path, short_uid).array.shape[0] == 17
    with pytest.raises(ValueError, match="SeriesInstanceUID"):
        dicom.read_folder(tmp_path, "1.2.3")


def compressed(buffers, syntax):
    """Las mismas series, comprimidas sin pérdida con el codificador propio de pydicom."""
    out = []
    for buffer in buffers:
        buffer.seek(0)  # otra lectura pudo dejarlo al final
        ds = pydicom.dcmread(buffer)
        ds.compress(syntax, encoding_plugin="pydicom")
        packed = io.BytesIO()
        ds.save_as(packed, enforce_file_format=True)
        packed.seek(0)
        out.append(packed)
    return out


def test_rle_compressed_series_reads_the_same_volume():
    from pydicom.uid import RLELossless

    files = series_files()
    plain = dicom.read_series(dicom.find_series(files)[0])
    packed = dicom.read_series(dicom.find_series(compressed(files, RLELossless))[0])
    assert np.array_equal(packed.array, plain.array)
    assert np.array_equal(packed.origin, plain.origin)


@pytest.mark.parametrize("syntax", ["JPEGLosslessProcess14_1", "JPEGLSLossless"])
def test_jpeg_lossless_series_reads_the_same_volume(syntax, tmp_path):
    """Los formatos más comunes en un PACS; se leen con python-gdcm."""
    pytest.importorskip("gdcm")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from comprimir_dicom import transcode

    plain, packed = tmp_path / "original", tmp_path / "comprimida"
    plain.mkdir()
    packed.mkdir()
    for k, buffer in enumerate(series_files()):
        (plain / f"{k:03d}.dcm").write_bytes(buffer.getvalue())
        transcode(plain / f"{k:03d}.dcm", packed / f"{k:03d}.dcm", syntax)
    header = pydicom.dcmread(next(packed.iterdir()), stop_before_pixels=True)
    assert header.file_meta.TransferSyntaxUID.is_compressed
    assert np.array_equal(dicom.read_folder(packed).array, dicom.read_folder(plain).array)


def test_a_missing_decoder_gives_a_clear_message(monkeypatch):
    import pydicom.pixels
    from pydicom.uid import RLELossless

    class Missing:
        is_available = False

    monkeypatch.setattr(pydicom.pixels, "get_decoder", lambda syntax: Missing())
    series = dicom.find_series(compressed(series_files(), RLELossless))[0]
    with pytest.raises(ValueError, match="python-gdcm"):
        dicom.read_series(series)
