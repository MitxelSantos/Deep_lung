"""Carga de las anotaciones de LNDb para evaluar el detector con la regla de LUNA16."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from evaluar_lndb import diameter_from_volume, load_lndb  # noqa: E402


def test_diameter_is_the_equivalent_sphere():
    volume = math.pi / 6 * 5**3  # esfera de 5 mm
    d = diameter_from_volume([volume, 0, float("nan")])
    assert abs(d[0] - 5) < 1e-9
    assert d[1:].tolist() == [-1.0, -1.0]  # sin volumen: diámetro por defecto de LUNA16


def test_reference_and_ignored(tmp_path):
    sphere = lambda d: math.pi / 6 * d**3  # noqa: E731
    csv = tmp_path / "gt.csv"
    csv.write_text(
        "LNDbID,RadID,RadFindingID,FindingID,x,y,z,AgrLevel,Nodule,Volume,Text\n"
        f"1,1,1,1,0,0,0,3,1,{sphere(6)},5\n"  # nódulo de 6 mm, 3 lectores
        f"1,2,1,2,10,0,0,1,1,{sphere(4)},5\n"  # nódulo de 4 mm, 1 lector
        f"1,1,2,3,20,0,0,1,1,{sphere(2)},5\n"  # menor de 3 mm: ignorado
        "1,1,3,4,30,0,0,1,0,,\n"  # no nódulo: ignorado, sin volumen
        f"12,1,1,1,0,0,0,2,1,{sphere(8)},5\n",
        encoding="utf-8",
    )
    nodules, ignored = load_lndb(csv)
    assert sorted(nodules) == ["LNDb-0001", "LNDb-0012"]
    assert len(nodules["LNDb-0001"][0]) == 2
    assert [round(d, 6) for d in nodules["LNDb-0001"][1]] == [6.0, 4.0]
    assert len(ignored["LNDb-0001"][0]) == 2 and ignored["LNDb-0001"][1][1] == -1.0

    strict, ignored_strict = load_lndb(csv, min_agreement=2)
    assert len(strict["LNDb-0001"][0]) == 1  # el de un solo lector pasa a ignorado
    assert len(ignored_strict["LNDb-0001"][0]) == 3
