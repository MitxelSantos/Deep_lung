"""Por qué el detector pierde nódulos: ¿no los ve o los ve mal ubicados?

Para cada nódulo anotado de una corrida terminada calcula la detección más cercana (con
cualquier puntaje), su distancia en radios del nódulo, el grosor de corte del estudio y cuánto
tejido denso lo rodea (pared torácica, vasos). Compara los perdidos con los encontrados y arma
una hoja con un recorte de cada nódulo perdido.

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\analizar_perdidos.py outputs\\detector\\monai_fold0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from deeplung import panel
from deeplung.data.volume import read_mhd, read_mhd_header
from deeplung.progress import console, make_progress, peak_ram_gb

NEAR, FAR = 2.0, 5.0  # en radios del nódulo


def surroundings(volume, center_xyz, diameter: float) -> float:
    """Fracción de vóxeles densos (> -400 HU) en una capa de 5 mm alrededor del nódulo.

    Es una aproximación: un valor alto indica un nódulo pegado a la pleura o a vasos.
    """
    r_in, r_out = diameter / 2 + 1.0, diameter / 2 + 6.0
    ijk = volume.world_to_voxel(center_xyz)[::-1]  # (z, y, x) del arreglo
    spacing = volume.spacing[::-1]
    half = np.ceil(r_out / spacing).astype(int)
    lo = np.maximum(np.round(ijk).astype(int) - half, 0)
    hi = np.minimum(np.round(ijk).astype(int) + half + 1, volume.array.shape)
    block = np.asarray(volume.array[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], np.float32)
    grids = np.meshgrid(
        *[(np.arange(a, b) - c) * s for a, b, c, s in zip(lo, hi, ijk, spacing, strict=True)],
        indexing="ij",
    )
    dist = np.sqrt(sum(g**2 for g in grids))
    shell = (dist >= r_in) & (dist <= r_out)
    return float((block[shell] > -400).mean()) if shell.any() else float("nan")


def classify(ratio: float) -> str:
    if ratio < 1:
        return "encontrado"
    if ratio < NEAR:
        return f"cerca (1 a {NEAR:g} radios)"
    if ratio < FAR:
        return f"a {NEAR:g} a {FAR:g} radios"
    return "sin detección cercana"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="Carpeta de la corrida, con detections.csv")
    args = parser.parse_args()

    run = panel.load_detector_run(args.run.name, args.run.parent)
    nodules, ignored = panel.load_annotations()
    root = panel.data_root(run.config)
    if root is None:
        raise SystemExit("No encuentro la carpeta de datos; indícala con DEEPLUNG_DATOS")
    data = Path(root) / "LUNA/Data"
    groups = dict(tuple(run.detections.groupby("seriesuid")))
    series = [uid for uid in run.done if uid in nodules]

    rows, crops = [], []
    with make_progress() as progress:
        task = progress.add_task("estudios con nódulos", total=len(series), info="")
        for uid in series:
            volume = read_mhd(data / f"{uid}.mhd")
            thickness = float(read_mhd_header(data / f"{uid}.mhd")["ElementSpacing"].split()[2])
            det = groups.get(uid, pd.DataFrame(columns=run.detections.columns))
            xyz = det[["coordX", "coordY", "coordZ"]].to_numpy(dtype=float).reshape(-1, 3)
            for center, diameter in zip(*nodules[uid], strict=True):
                dist = np.sqrt(((xyz - center) ** 2).sum(axis=1)) if len(xyz) else np.array([])
                j = int(dist.argmin()) if len(dist) else None
                radius = diameter / 2
                inside = det["probability"].to_numpy()[dist < radius] if len(dist) else []
                row = {
                    "seriesuid": uid,
                    "diámetro (mm)": round(diameter, 1),
                    "grosor de corte (mm)": thickness,
                    "tejido denso alrededor": round(surroundings(volume, center, diameter), 3),
                    "detección más cercana (mm)": round(float(dist[j]), 1)
                    if j is not None
                    else None,
                    "en radios": round(float(dist[j] / radius), 2) if j is not None else None,
                    "puntaje de la más cercana": round(float(det["probability"].iloc[j]), 3)
                    if j is not None
                    else None,
                    "mejor puntaje dentro del radio": round(float(max(inside)), 3)
                    if len(inside)
                    else None,
                    "coordX": center[0],
                    "coordY": center[1],
                    "coordZ": center[2],
                }
                row["resultado"] = classify(float(dist[j] / radius) if j is not None else np.inf)
                rows.append(row)
                if row["resultado"] != "encontrado":
                    marks = panel.viewer_marks(
                        det, ([center], [diameter]), ignored.get(uid, ([], []))
                    )
                    image = panel.render_slice(volume, center, marks, half_mm=20, scale=4)
                    crops.append((image, row))
            del volume
            progress.update(task, advance=1, info=f"RAM {peak_ram_gb() or 0:.1f} GB")

    table = pd.DataFrame(rows)
    table.to_csv(args.run / "nodulos_analisis.csv", index=False)
    missed = table[table["resultado"] != "encontrado"]
    found = table[table["resultado"] == "encontrado"]

    console.print(f"\n[bold]{len(missed)} perdidos de {len(table)} nódulos[/bold]\n")
    console.print(missed["resultado"].value_counts().to_string(), "\n")
    cols = ["diámetro (mm)", "grosor de corte (mm)", "tejido denso alrededor"]
    summary = pd.DataFrame(
        {"perdidos (mediana)": missed[cols].median(), "encontrados (mediana)": found[cols].median()}
    )
    console.print(summary.round(2).to_string(), "\n")
    show = [
        "seriesuid",
        "diámetro (mm)",
        "grosor de corte (mm)",
        "tejido denso alrededor",
        "detección más cercana (mm)",
        "en radios",
        "puntaje de la más cercana",
        "resultado",
    ]
    view = missed[show].assign(seriesuid=lambda d: "…" + d["seriesuid"].str[-8:])
    console.print(view.sort_values("en radios").to_string(index=False))

    # Hoja de recortes: 40 mm alrededor de cada nódulo perdido, en su corte central
    if crops:
        size, cols_n, label_h = crops[0][0].width, 5, 46
        rows_n = int(np.ceil(len(crops) / cols_n))
        sheet = Image.new("RGB", (cols_n * size, rows_n * (size + label_h)), "black")
        draw = ImageDraw.Draw(sheet)
        font = panel._font(14)
        for i, (image, row) in enumerate(sorted(crops, key=lambda c: c[1]["en radios"] or 99)):
            x, y = (i % cols_n) * size, (i // cols_n) * (size + label_h)
            sheet.paste(image.resize((size, size)), (x, y + label_h))
            text = (
                f"{i + 1}. {row['diámetro (mm)']:.0f} mm, "
                f"corte {row['grosor de corte (mm)']:.1f} mm\n"
                f"a {row['en radios']:.2f} radios, puntaje {row['puntaje de la más cercana']:.2f}"
            )
            draw.multiline_text((x + 4, y + 2), text, fill="white", font=font, spacing=4)
        sheet.save(args.run / "perdidos.png")
        console.print(f"\nRecortes en {args.run / 'perdidos.png'}")

    summary_json = {
        "nodules": len(table),
        "missed": len(missed),
        "missed_by_category": missed["resultado"].value_counts().to_dict(),
        "median_missed": missed[cols].median().to_dict(),
        "median_found": found[cols].median().to_dict(),
    }
    (args.run / "nodulos_analisis.json").write_text(json.dumps(summary_json, indent=2), "utf-8")


if __name__ == "__main__":
    main()
