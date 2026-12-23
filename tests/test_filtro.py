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


def test_hard_negatives_skip_nodules_and_ignored_findings():
    from negativos_dificiles import hard_negatives

    det = pd.DataFrame(
        {
            "seriesuid": ["a", "a", "a", "b"],
            "coordX": [0.0, 7.0, 50.0, 0.0],
            "coordY": [0.0, 0.0, 0.0, 0.0],
            "coordZ": [0.0, 0.0, 0.0, 0.0],
            "probability": [0.9, 0.8, 0.7, 0.6],
        }
    )
    nodules = {"a": ([[0.0, 0.0, 0.0]], [10.0])}  # radio 5: 1,5 radios = 7,5 mm
    ignored = {"b": ([[3.0, 0.0, 0.0]], [-1.0])}  # sin diámetro: al menos 5 mm
    out = hard_negatives(det, nodules, ignored)
    assert out.probability.tolist() == [0.7]


def test_derived_cubes_keep_the_patient_and_the_policy():
    from deeplung.data.cubes import patient_key as cube_key
    from deeplung.data.privacy import PUBLIC, policy_for

    assert cube_key("luna16_dificiles", {"patient_id": "p", "patient_dataset": "luna16"}) == (
        "luna16/p"
    )
    assert cube_key("lndb", {"patient_id": "p"}) == "lndb/p"
    assert policy_for("luna16_dificiles") is PUBLIC["luna16"]
