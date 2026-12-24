import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).resolve().parents[1] / "scripts").glob("*.py"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_every_script_shows_its_help_without_doing_anything(script, tmp_path):
    """--help solo muestra la ayuda: antes, descargar_externos.py lo tomaba como carpeta."""
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-500:]
    assert "usage" in result.stdout.lower()
    assert not any(tmp_path.iterdir()), "--help no debería crear archivos"
