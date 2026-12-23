"""Reanudación del script del detector: un estudio a medias se repite completo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluar_detector import FIELDS, finished_series  # noqa: E402


def test_half_written_study_is_dropped_and_repeated(tmp_path):
    out = tmp_path / "detections.csv"
    out.write_text(
        ",".join(FIELDS) + "\n"
        "a,1,2,3,4,4,4,0.9\n"
        "a,5,6,7,4,4,4,0.8\n"
        "b,1,2,3,4,4,4,0.7\n"  # b no llegó a done.txt
        "c,1,2",  # línea cortada
        encoding="utf-8",
    )
    (tmp_path / "done.txt").write_text("a\nvacio\n")  # "vacio": terminado sin detecciones
    assert finished_series(out) == {"a", "vacio"}
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines == [",".join(FIELDS), "a,1,2,3,4,4,4,0.9", "a,5,6,7,4,4,4,0.8"]


def test_old_runs_without_done_file_keep_working(tmp_path):
    out = tmp_path / "detections.csv"
    out.write_text(",".join(FIELDS) + "\na,1,2,3,4,4,4,0.9\n", encoding="utf-8")
    assert finished_series(out) == {"a"}
    assert finished_series(tmp_path / "no_existe.csv") == set()
