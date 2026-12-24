"""Recarga del paquete en un panel abierto.

Streamlit solo vuelve a importar los módulos que están en la carpeta de la app (``app/``) o en
PYTHONPATH. ``src/deeplung`` no está en ninguna de las dos, así que un panel abierto seguía con
la versión del paquete que importó al arrancar. Las páginas sí se releen en cada visita, y
fallaban al llamar a una función agregada después (``AttributeError``).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_STAMP = "_recarga_stamp"


def _newest_change(folder: Path) -> int:
    return max((p.stat().st_mtime_ns for p in folder.rglob("*.py")), default=0)


def reload_if_changed(name: str = "deeplung") -> bool:
    """Vuelve a importar el paquete si alguno de sus .py cambió desde que se importó.

    Devuelve True si lo recargó. La marca de tiempo se guarda en el propio paquete: sobrevive
    entre ejecuciones de la página y se renueva al recargarlo. Pensado para el panel local, con
    un solo usuario; no es seguro si otro hilo está importando el paquete al mismo tiempo.
    """
    package = importlib.import_module(name)
    now = _newest_change(Path(package.__file__).parent)
    loaded = getattr(package, _STAMP, None)
    if loaded is None:
        setattr(package, _STAMP, now)
        return False
    if now == loaded:
        return False
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]
    setattr(importlib.import_module(name), _STAMP, now)
    return True
