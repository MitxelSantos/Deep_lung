from pathlib import Path

import pandas as pd
import streamlit as st

from deeplung import panel
from deeplung.data.volume import read_mhd

GREEN, ORANGE, GRAY = "#22c55e", "#f97316", "#94a3b8"


@st.cache_data(show_spinner=False)
def annotations():
    return panel.load_annotations()


@st.cache_resource(max_entries=4, show_spinner="Abriendo el estudio...")
def volume(path: str):
    return read_mhd(path)


runs = panel.list_detector_runs()
if not runs:
    st.info(
        "Corre scripts\\evaluar_detector.py y aquí aparecerá su avance.",
        title="Todavía no hay corridas del detector",
    )
    st.stop()

name = st.selectbox("Corrida", runs, key="detector_run", bind="query-params")
st.caption(
    "Se actualiza solo cada 10 segundos. Verde: nódulo anotado. Naranja: detección, con su "
    "puntaje. Gris: hallazgo que el reto ignora."
)


@st.fragment(run_every="10s")
def live():
    run = panel.load_detector_run(name)
    nodules, ignored = annotations()
    table, results = panel.scan_table(run, nodules, ignored)
    st.session_state.detector_done = run.done

    total_nodules = int(table["nódulos"].sum()) if len(table) else 0
    found = int(table["encontrados"].sum()) if len(table) else 0
    froc = panel.froc_table(results)
    finished = len(run.done) >= run.total

    with st.container(horizontal=True):
        st.metric("Estudios", f"{len(run.done)} de {run.total}", border=True)
        st.metric(
            "Tiempo restante",
            "terminado" if finished else panel.format_duration(run.eta_seconds()),
            border=True,
            help="Promedio de los últimos estudios por los que faltan.",
        )
        st.metric(
            "Nódulos encontrados",
            f"{found} de {total_nodules}",
            border=True,
            help="Con cualquier puntaje, sobre los estudios ya hechos.",
        )
        st.metric(
            "CPM parcial",
            "-" if froc is None else f"{froc['sensibilidad'].mean():.3f}",
            border=True,
            help="Sensibilidad media a 1/8, 1/4, 1/2, 1, 2, 4 y 8 falsos positivos por estudio.",
        )
    st.progress(
        min(len(run.done) / max(run.total, 1), 1.0),
        text=f"Última actualización {panel.age(run.last_update)}",
    )

    left, right = st.columns([3, 2])
    with left.card("FROC parcial", icon=":material/show_chart:", caption="Estudios ya hechos"):
        if froc is None:
            st.caption("Aparece cuando haya un estudio con nódulos.")
        else:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": froc[["falsos por estudio", "sensibilidad"]]},
                    "xAxis": {"type": "category", "name": "falsos positivos por estudio"},
                    "yAxis": {"type": "value", "min": 0, "max": 1, "name": "sensibilidad"},
                    "series": [{"type": "line", "label": {"show": True, "formatter": "percent"}}],
                },
                height=300,
                alt=(
                    f"Sensibilidad de {froc['sensibilidad'].iloc[0]:.0%} con 1/8 de falso "
                    f"positivo por estudio a {froc['sensibilidad'].iloc[-1]:.0%} con 8"
                ),
            )
    with right.card("Por estudio", icon=":material/table_rows:", caption="El último arriba"):
        shown = table.iloc[::-1].assign(estudio=lambda d: "…" + d["estudio"].str[-8:])
        st.dataframe(shown, hide_index=True, height=300, alt="Resultado de cada estudio terminado")


live()

st.subheader("Visor", anchor=False)
done = st.session_state.get("detector_done", [])
if not done:
    st.caption("Aparece cuando termine el primer estudio.")
    st.stop()

run = panel.load_detector_run(name)
nodules, ignored = annotations()
root = run.config.get("root")
if not root:
    st.warning("La corrida no guardó la carpeta de datos (config.json).", title="Sin imágenes")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    uid = st.selectbox(
        "Estudio",
        done[::-1],
        format_func=lambda u: "…" + u[-12:],
        key="viewer_study",
    )
    threshold = st.slider(
        "Mostrar detecciones con puntaje desde", 0.0, 1.0, 0.5, 0.05, key="viewer_threshold"
    )

det = run.detections[run.detections["seriesuid"] == uid]
det = det[det["probability"] >= threshold].sort_values("probability", ascending=False)
marks = [
    {"xyz": xyz, "diameter": d, "color": GREEN, "text": f"nódulo {d:.0f} mm", "kind": "nódulo"}
    for xyz, d in zip(*nodules.get(uid, ([], [])), strict=True)
]
marks += [
    {"xyz": xyz, "diameter": d if d > 0 else 10, "color": GRAY, "text": "ignorado", "kind": "x"}
    for xyz, d in zip(*ignored.get(uid, ([], [])), strict=True)
]
marks += [
    {
        "xyz": [r.coordX, r.coordY, r.coordZ],
        "diameter": float(max(r.sizeX, r.sizeY)) if "sizeX" in det else 6.0,
        "color": ORANGE,
        "text": f"{r.probability:.2f}",
        "kind": "detección",
        "below": True,
    }
    for r in det.itertuples()
]


def label(mark: dict) -> str:
    return mark["text"] if mark["kind"] == "nódulo" else f"detección {mark['text']}"


targets = [m for m in marks if m["kind"] in ("nódulo", "detección")]
if not targets:
    st.caption("Este estudio no tiene nódulos anotados ni detecciones sobre el umbral.")
    st.stop()

choice = st.pills(
    "Ir a",
    range(len(targets)),
    format_func=lambda i: label(targets[i]),
    default=0,
    required=True,
    key=f"viewer_target_{uid}",
)
target = targets[choice]
path = Path(root) / "LUNA/Data" / f"{uid}.mhd"
if not path.exists():
    st.error(f"No encuentro {path}", title="Falta el estudio")
    st.stop()
vol = volume(str(path))
z = target["xyz"][2]
full, zoom = st.columns([3, 2])
full.image(
    panel.render_slice(vol, target["xyz"], marks, scale=2),
    caption=f"Corte axial en z = {z:.1f} mm",
    alt=f"Corte axial completo con {label(target)} marcado",
)
zoom.image(
    panel.render_slice(vol, target["xyz"], marks, half_mm=25, scale=6),
    caption="Acercamiento de 50 mm",
    alt=f"Acercamiento de 50 mm alrededor de {label(target)}",
)
with st.expander("Detecciones de este estudio"):
    st.dataframe(
        pd.DataFrame(det).drop(columns="seriesuid"),
        hide_index=True,
        alt="Detecciones del estudio sobre el umbral, de mayor a menor puntaje",
    )
