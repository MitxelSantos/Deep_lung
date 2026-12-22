import os
from pathlib import Path

import pandas as pd
import streamlit as st

from deeplung import panel
from deeplung.data.volume import read_mhd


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

with st.container(horizontal=True, vertical_alignment="bottom"):
    name = st.selectbox("Corrida", runs, key="detector_run", bind="query-params")
    head = panel.load_detector_run(name)
    if roi := head.config.get("roi"):
        st.badge(f"Ventana {'x'.join(map(str, roi))}", icon=":material/crop_free:", color="blue")

# Una corrida terminada ya no cambia: se deja de releer cada 10 segundos
already_finished = head.finished
st.caption("Corrida terminada." if already_finished else "Se actualiza sola cada 10 segundos.")


@st.fragment(run_every=None if already_finished else "10s")
def live():
    run = panel.load_detector_run(name)
    nodules, ignored = annotations()
    table, results = panel.scan_table(run, nodules, ignored)
    st.session_state.detector_done = run.done

    total_nodules = int(table["nódulos"].sum()) if len(table) else 0
    found = int(table["encontrados"].sum()) if len(table) else 0
    froc = panel.froc_table(results)
    final = (run.metrics or {}).get("all_scans") if run.finished else None

    with st.container(horizontal=True):
        st.metric("Estudios", f"{len(run.done)} de {run.total}", border=True)
        st.metric(
            "Tiempo restante",
            "terminado" if run.finished else panel.format_duration(run.eta_seconds()),
            border=True,
            help="Promedio de los últimos estudios por los que faltan.",
        )
        st.metric(
            "Nódulos encontrados",
            f"{found} de {total_nodules}",
            border=True,
            help="Con cualquier puntaje, sobre los estudios ya hechos.",
        )
        if final:
            low, high = final["cpm_ci95"]
            st.metric(
                "CPM",
                f"{final['cpm']:.3f}",
                border=True,
                help=f"IC 95 % de {low:.3f} a {high:.3f} (bootstrap por paciente).",
            )
        else:
            st.metric(
                "CPM parcial",
                "-" if froc is None else f"{froc['sensibilidad'].mean():.3f}",
                border=True,
                help="Sensibilidad media a 1/8, 1/4, 1/2, 1, 2, 4 y 8 falsos positivos por "
                "estudio.",
            )
    st.progress(
        min(len(run.done) / max(run.total, 1), 1.0),
        text=f"Último estudio terminado {panel.age(run.last_update)}",
    )

    left, right = st.columns([3, 2])
    with left.card("FROC", icon=":material/show_chart:", caption="Estudios ya hechos"):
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
    sizes = panel.size_table(run, nodules)
    with right.card(
        "Por tamaño",
        icon=":material/straighten:",
        caption="Nódulos encontrados con cualquier puntaje",
    ):
        if not sizes["nódulos"].sum():
            st.caption("Aparece cuando haya un estudio con nódulos.")
        else:
            worst = sizes.dropna().sort_values("sensibilidad").iloc[0]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": sizes[["diámetro", "sensibilidad"]].fillna(0)},
                    "xAxis": {"type": "category", "name": "diámetro"},
                    "yAxis": {"type": "value", "min": 0, "max": 1, "name": "sensibilidad"},
                    "series": [{"type": "bar", "label": {"show": True, "formatter": "percent"}}],
                },
                height=300,
                alt=(
                    f"Sensibilidad por diámetro; la más baja es {worst['sensibilidad']:.0%} "
                    f"en los nódulos de {worst['diámetro']} ({worst['encontrados']} de "
                    f"{worst['nódulos']})"
                ),
            )

    with st.card("Por estudio", icon=":material/table_rows:", caption="El último arriba"):
        shown = table.iloc[::-1].assign(estudio=lambda d: "…" + d["estudio"].str[-12:])
        st.dataframe(
            shown,
            hide_index=True,
            height=250,
            column_config={
                "estudio": st.column_config.TextColumn(help="Final del SeriesInstanceUID"),
                "nódulos": st.column_config.NumberColumn(help="Anotados en el estudio"),
                "encontrados": st.column_config.ProgressColumn(
                    help="Nódulos con alguna detección a menos de su radio",
                    format="%d",
                    min_value=0,
                    max_value=max(int(table["nódulos"].max()), 1) if len(table) else 1,
                ),
                "falsos > 0,5": st.column_config.NumberColumn(
                    help="Detecciones con puntaje mayor que 0,5 lejos de todo nódulo"
                ),
            },
            alt="Resultado de cada estudio terminado, el último arriba",
        )


live()

st.subheader("Visor", anchor=False)
done = st.session_state.get("detector_done", [])
if not done:
    st.caption("Aparece cuando termine el primer estudio.")
    st.stop()

run = head if already_finished else panel.load_detector_run(name)
nodules, ignored = annotations()
# En Docker los datos están en /datos; DEEPLUNG_DATOS manda sobre la ruta guardada en la corrida
root = os.environ.get("DEEPLUNG_DATOS") or run.config.get("root")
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
marks = panel.viewer_marks(det, nodules.get(uid, ([], [])), ignored.get(uid, ([], [])))

st.markdown(
    ":green[**◯ nódulo encontrado**] · :red[**◯ nódulo perdido**] · "
    ":orange[**▢ detección acertada**] · :violet[**▢ falso positivo**] · "
    ":gray[**◯ hallazgo ignorado**]"
)
count = pd.Series([m["kind"] + ":" + m["status"] for m in marks]).value_counts()


def n(key: str) -> int:
    return int(count.get(key, 0))


st.caption(
    f"Con puntaje desde {threshold:.2f}: {n('nódulo:encontrado')} de "
    f"{n('nódulo:encontrado') + n('nódulo:perdido')} nódulos encontrados, "
    f"{n('detección:acierto')} detecciones acertadas y {n('detección:falso positivo')} falsos "
    "positivos. Al bajar el umbral aparecen más detecciones: se encuentran más nódulos, pero "
    "también suben los falsos positivos."
)
with st.expander("¿Qué significa cada marca?", icon=":material/help:"):
    st.markdown(
        "- **Círculos: lo que anotaron los radiólogos.** En LUNA16, cuatro radiólogos revisaron "
        "cada estudio. Un nódulo de 3 mm o más que marcaron al menos tres de ellos es la "
        "*verdad de referencia*. El círculo tiene el diámetro anotado.\n"
        "  - :green[Verde]: alguna detección mostrada cae dentro de su radio, así que el "
        "detector lo **encontró**.\n"
        "  - :red[Rojo]: ninguna detección mostrada cae dentro; el detector lo **perdió** con "
        "este umbral.\n"
        "- **Cuadrados: lo que propone el detector**, con su puntaje de 0 a 1 (qué tan seguro "
        "está de que ahí hay un nódulo). Solo se muestran los que superan el umbral.\n"
        "  - :orange[Naranja]: cae dentro de un nódulo anotado, es un **acierto**.\n"
        "  - :violet[Violeta]: no cae en ningún nódulo, es un **falso positivo**.\n"
        "- **Gris: hallazgos ignorados.** Son marcas que el reto no cuenta ni a favor ni en "
        "contra: nódulos de menos de 3 mm, nódulos que marcaron solo uno o dos radiólogos, o "
        "lesiones que no son nódulos. Una detección que cae ahí no es acierto ni falso "
        "positivo.\n\n"
        "Una marca solo se dibuja en los cortes que atraviesa. Con el control de cortes puedes "
        "ver dónde empieza y termina."
    )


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
step = float(vol.spacing[2])
with st.container(horizontal=True, vertical_alignment="bottom"):
    window = st.segmented_control(
        "Ventana",
        list(panel.WINDOWS),
        default="pulmón",
        required=True,
        key="viewer_window",
        help="Pulmón: -1000 a 400 HU. Mediastino: -160 a 240 HU.",
    )
    slices = st.slider(
        "Cortes desde el centro",
        -15,
        15,
        0,
        key=f"viewer_dz_{uid}_{choice}",
        help=f"Cada corte son {step:.2f} mm. Sirve para ver dónde empieza y termina la marca.",
    )
dz = slices * step
z = target["xyz"][2] + dz
hu = panel.WINDOWS[window]
full, zoom = st.columns([3, 2])
full.image(
    panel.render_slice(vol, target["xyz"], marks, scale=2, window=hu, dz_mm=dz),
    caption=f"Corte axial en z = {z:.1f} mm ({dz:+.1f} mm del centro)",
    alt=f"Corte axial completo a {dz:+.1f} mm de {label(target)}",
)
zoom.image(
    panel.render_slice(vol, target["xyz"], marks, half_mm=25, scale=6, window=hu, dz_mm=dz),
    caption="Acercamiento de 50 mm",
    alt=f"Acercamiento de 50 mm alrededor de {label(target)}",
)
with st.expander("Detecciones de este estudio"):
    st.dataframe(
        det.drop(columns="seriesuid").assign(
            resultado=[m["status"] for m in marks if m["kind"] == "detección"]
        ),
        hide_index=True,
        alt="Detecciones del estudio sobre el umbral, de mayor a menor puntaje, con su resultado",
    )
