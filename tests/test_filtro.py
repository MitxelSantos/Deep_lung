"""Combinación del puntaje del detector con el de la ResNet29."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from filtrar_resnet29 import combine, patient_key  # noqa: E402


def test_weight_zero_keeps_detector_and_one_uses_classifier():
    det = pd.DataFrame({"probability": [0.9, 0.2]})
    assert combine(det, [0.1, 0.8], 0.0)["probability"].tolist() == [0.9, 0.2]
    assert combine(det, [0.1, 0.8], 1.0)["probability"].tolist() == [0.1, 0.8]
    assert combine(det, [0.1, 0.8], 0.5)["probability"].round(4).tolist() == [0.3, 0.4]
    assert det["probability"].tolist() == [0.9, 0.2]  # no modifica la entrada


def test_patient_key_matches_training_names():
    assert patient_key("LNDb-0007") == "lndb/LNDb-0007"
    assert patient_key("1.3.6.1.4") == "luna16/1.3.6.1.4"
