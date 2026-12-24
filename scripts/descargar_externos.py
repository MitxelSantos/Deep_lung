"""Descarga los archivos públicos auxiliares y verifica sus sumas de control.

Uso (PowerShell, desde la raíz del repositorio):
    python scripts\\descargar_externos.py data\\external

Descarga unos 130 MB:
- LNDb (Zenodo 8348419): máscaras de los radiólogos y tablas de características.
- LUNA16 (Zenodo 3723295 y 4121926): script oficial de evaluación con los hallazgos ignorados.
- Detector RetinaNet de MONAI entrenado en el fold 0 de LUNA16, con su licencia Apache-2.0.

Además escribe luna16/official_folds.csv. Los diez subconjuntos oficiales pesan más de 60 GB,
así que no se descargan: solo se lee el índice de cada zip, con peticiones por rangos.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

HEADERS = {"User-Agent": "deep-lung"}
HF = "https://huggingface.co/MONAI/lung_nodule_ct_detection/resolve/main/"
MONAI_SHA256 = "b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01"


def fetch(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 300) -> bytes:
    headers = dict(HEADERS)
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=timeout
            ) as r:
                if byte_range and r.status != 206:
                    raise RuntimeError("El servidor no admite descargas por rangos")
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError


class RemoteFile(io.RawIOBase):
    """Archivo remoto de solo lectura, para que zipfile lea solo el índice."""

    def __init__(self, url: str, size: int, block: int = 300_000):
        self.url, self.size, self.block = url, size, block
        self.pos, self.cache_start, self.cache = 0, 0, b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        end = self.cache_start + len(self.cache)
        if not (self.cache_start <= self.pos and self.pos + n <= end):
            start = max(0, min(self.pos, self.size - self.block))
            stop = min(self.size, max(self.pos + n, start + self.block))
            self.cache_start, self.cache = start, fetch(self.url, (start, stop - 1), 60)
        offset = self.pos - self.cache_start
        self.pos += n
        return self.cache[offset : offset + n]


def zenodo_files(record: int) -> dict[str, dict]:
    data = json.loads(fetch(f"https://zenodo.org/api/records/{record}", timeout=120))
    return {f["key"]: f for f in data["files"]}


def download(url: str, path: Path, algorithm: str, expected: str | None) -> str:
    if (
        path.exists()
        and expected
        and hashlib.new(algorithm, path.read_bytes()).hexdigest() == expected
    ):
        return f"{path.name}: ya estaba"
    data = fetch(url)
    digest = hashlib.new(algorithm, data).hexdigest()
    if expected and digest != expected:
        raise RuntimeError(f"{path.name}: la suma de control no coincide")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return f"{path.name}: {len(data) / 1e6:.1f} MB " + (
        "verificado" if expected else "sin suma publicada"
    )


def subset_series(file: dict) -> list[str]:
    names = zipfile.ZipFile(RemoteFile(file["links"]["self"], file["size"])).namelist()
    return sorted(
        {PurePosixPath(n).stem for n in names if n.endswith(".mhd") and "__MACOSX" not in n}
    )


def main(root: Path) -> None:
    luna = {**zenodo_files(3723295), **zenodo_files(4121926)}
    lndb = zenodo_files(8348419)
    jobs = [
        (f["links"]["self"], root / "lndb" / key, "md5", f["checksum"].removeprefix("md5:"))
        for key, f in lndb.items()
        if key in {"masks.rar", "allNods.csv", "chars_trainNodules.csv", "README.pdf", "help.txt"}
    ]
    script = luna["evaluationScript.zip"]
    jobs.append(
        (
            script["links"]["self"],
            root / "luna16/evaluationScript.zip",
            "md5",
            script["checksum"].removeprefix("md5:"),
        )
    )
    jobs.append((HF + "models/model.pt", root / "monai_retinanet/model.pt", "sha256", MONAI_SHA256))
    for name in (
        "LICENSE",
        "configs/train.json",
        "configs/inference.json",
        "configs/metadata.json",
    ):
        jobs.append((HF + name, root / "monai_retinanet" / name, "sha256", None))

    with ThreadPoolExecutor(5) as pool:
        downloads = [pool.submit(download, *job) for job in jobs]
        subsets = [pool.submit(subset_series, luna[f"subset{k}.zip"]) for k in range(10)]
        for future in downloads:
            print(future.result())
        folds = {s: k for k, future in enumerate(subsets) for s in future.result()}

    if len(folds) != 888:
        raise RuntimeError(f"Se esperaban 888 series y hay {len(folds)}")
    with open(root / "luna16/official_folds.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "patient_id", "fold"])
        writer.writerows(("luna16", s, k) for s, k in sorted(folds.items()))
    print("official_folds.csv: 888 series en 10 folds")
    print("Falta descomprimir masks.rar y evaluationScript.zip (ver README).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("carpeta", type=Path, help="destino, normalmente data\\external")
    main(parser.parse_args().carpeta)
