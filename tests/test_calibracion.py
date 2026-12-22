import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibrar_desplazamiento import apply  # noqa: E402


def test_correction_moves_detection_back_in_lps():
    # Una detección corrida +2 mm a la derecha y +1 mm arriba (RAS) de un nódulo en el origen.
    # En LPS, «derecha» es x negativo: la detección está en x = -2.
    det = pd.DataFrame(
        {
            "coordX": [-2.0],
            "coordY": [0.0],
            "coordZ": [1.0],
            "sizeX": [10.0],
            "sizeY": [10.0],
            "sizeZ": [10.0],
            "probability": [0.9],
        }
    )
    model = {
        "x": {"pendiente": 0.1, "constante": 1.0},  # 0,1 * 10 + 1 = 2 mm
        "y": {"pendiente": 0.0, "constante": 0.0},
        "z": {"pendiente": 0.0, "constante": 1.0},
    }
    fixed = apply(det, model)
    assert fixed[["coordX", "coordY", "coordZ"]].iloc[0].tolist() == [0.0, 0.0, 0.0]
    assert det["coordX"].iloc[0] == -2.0  # no modifica la tabla original
