import os
import sys

from deeplung import recarga


def test_reloads_the_package_only_when_a_file_changed(tmp_path, monkeypatch):
    package = tmp_path / "paquete_de_prueba"
    package.mkdir()
    (package / "__init__.py").write_text("")
    module = package / "modulo.py"
    module.write_text("A = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        import paquete_de_prueba.modulo as old

        assert not recarga.reload_if_changed("paquete_de_prueba")  # primera vez: solo la marca
        assert not recarga.reload_if_changed("paquete_de_prueba")  # nada cambió

        module.write_text(
            "A = 1\nB = 2  # función agregada con el panel abierto\n", encoding="utf-8"
        )
        later = module.stat().st_mtime + 5
        os.utime(module, (later, later))
        assert recarga.reload_if_changed("paquete_de_prueba")
        import paquete_de_prueba.modulo as new

        assert new is not old
        assert new.B == 2
        assert not recarga.reload_if_changed("paquete_de_prueba")  # la marca se renovó
    finally:
        for key in [k for k in sys.modules if k.startswith("paquete_de_prueba")]:
            del sys.modules[key]
