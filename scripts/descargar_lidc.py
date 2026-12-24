"""Descarga de TCIA las series DICOM originales de LIDC-IDRI que forman un fold de LUNA16.

LUNA16 salió de LIDC-IDRI: su seriesuid es el SeriesInstanceUID del DICOM original. Con estas
series se prueba el lector DICOM con archivos reales de tomógrafo y se compara contra los .mhd
ya evaluados. LIDC-IDRI es público, no necesita cuenta y tiene licencia CC BY 3.0; al usarlo
hay que citarlo: https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX

Cada serie queda en <destino>/<seriesuid>/. Si se interrumpe, al volver a lanzarlo salta las
series completas y repite la que quedó a medias.

Uso (PowerShell, en la carpeta del proyecto):
    # Las 89 series del subconjunto 0, a data\\lidc_idri
    .venv\\Scripts\\python scripts\\descargar_lidc.py --fold 0
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

from deeplung.progress import keep_awake, make_progress

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
HEADERS = {"User-Agent": "deeplung-research-client"}
DONE = ".completa.json"


def get_json(url: str, retries: int = 3):
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return None


def series_size(uid: str) -> tuple[int, int]:
    """Bytes y número de archivos de una serie, según TCIA."""
    info = get_json(f"{API}/getSeriesSize?SeriesInstanceUID={uid}")[0]
    return int(info["TotalSizeInBytes"]), int(info["ObjectCount"])


def is_complete(folder: Path, count: int) -> bool:
    marker = folder / DONE
    if not marker.exists():
        return False
    return json.loads(marker.read_text(encoding="utf-8")).get("archivos") == count and (
        len(list(folder.glob("*.dcm"))) == count
    )


def extract_dicom(archive: Path, folder: Path) -> int:
    """Extrae solo los .dcm, con su nombre de archivo y sin carpetas del ZIP.

    El ZIP viene de internet: un nombre como ../../x.dcm no puede escribir fuera de la carpeta.
    """
    folder.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = PurePosixPath(member.filename.replace("\\", "/")).name
            if member.is_dir() or not name.lower().endswith(".dcm") or name.startswith("."):
                continue
            with zf.open(member) as src, open(folder / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            written += 1
    return written


def download(uid: str, dest: Path, on_bytes) -> int:
    """Descarga una serie; llama on_bytes(n) por cada bloque. Devuelve el número de archivos."""
    url = f"{API}/getImage?SeriesInstanceUID={uid}"
    request = urllib.request.Request(url, headers=HEADERS)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "serie.zip"
        with urllib.request.urlopen(request, timeout=300) as response, open(archive, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                on_bytes(len(chunk))
        partial = Path(tmp) / "dcm"
        written = extract_dicom(archive, partial)
        if dest.exists():
            shutil.rmtree(dest)  # una descarga anterior que quedó a medias
        partial.rename(dest)
    return written


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--fold", type=int, nargs="+", default=[0], help="subconjuntos de LUNA16")
    parser.add_argument(
        "--folds", type=Path, default=Path("data/external/luna16/official_folds.csv")
    )
    parser.add_argument("--series", type=Path, help="archivo con un seriesuid por línea")
    parser.add_argument("--destino", type=Path, default=Path("data/lidc_idri"))
    parser.add_argument(
        "--paralelas", type=int, default=4, help="descargas a la vez (TCIA limita cada una)"
    )
    args = parser.parse_args()

    if args.series:
        series = args.series.read_text(encoding="utf-8").split()
    else:
        with open(args.folds, newline="", encoding="utf-8") as f:
            series = sorted(
                r["patient_id"] for r in csv.DictReader(f) if int(r["fold"]) in args.fold
            )
    args.destino.mkdir(parents=True, exist_ok=True)

    print(f"Consultando el tamaño de {len(series)} series en TCIA...")
    sizes = {uid: series_size(uid) for uid in series}
    pending = [u for u in series if not is_complete(args.destino / u, sizes[u][1])]
    total = sum(sizes[u][0] for u in pending)
    print(
        f"{len(series) - len(pending)} ya descargadas; faltan {len(pending)} ({total / 1e9:.1f} GB)"
    )

    def fetch(uid: str) -> str | None:
        """Descarga y verifica una serie; devuelve un mensaje de error o None."""
        try:
            written = download(uid, args.destino / uid, lambda n: progress.advance(task, n / 1e6))
        except OSError as error:
            return f"falló: {error}"
        if written != sizes[uid][1]:
            return f"{written} archivos; TCIA dice {sizes[uid][1]}"
        done = {"archivos": written, "bytes": sizes[uid][0], "fuente": "TCIA LIDC-IDRI"}
        (args.destino / uid / DONE).write_text(json.dumps(done), encoding="utf-8")
        return None

    failed = []
    with keep_awake(), make_progress() as progress:
        task = progress.add_task("MB", total=round(total / 1e6), info="")
        with ThreadPoolExecutor(max_workers=max(1, args.paralelas)) as pool:
            futures = {pool.submit(fetch, uid): uid for uid in pending}
            for k, future in enumerate(as_completed(futures), 1):
                uid = futures[future]
                if error := future.result():
                    failed.append(uid)
                    progress.console.print(f"[red]{uid[-12:]}: {error}")
                progress.update(task, info=f"{k} de {len(pending)} series")

    if failed:
        raise SystemExit(f"{len(failed)} series fallaron; vuelve a lanzarlo para reintentar")
    print(f"Listo: {len(series)} series en {args.destino}")


if __name__ == "__main__":
    main()
