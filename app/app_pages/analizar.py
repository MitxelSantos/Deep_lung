"""Analizar un estudio nuevo: detector de MONAI con la corrección de posición, en este equipo."""

from pathlib import Path

import streamlit as st

from deeplung import analysis, panel, ui
from deeplung.data import dicom, privacy

st.warning(
    "Herramienta de investigación. **No es un dispositivo médico** y su resultado no sirve "
    "para diagnosticar ni para decidir un tratamiento. Un radiólogo debe revisar cada estudio.",
    icon=":material/science:",
)
st.caption(
    "El estudio se procesa solo en este equipo: no se envía a internet ni se guarda. Lo que "
    "subes se copia a memoria y su carpeta temporal se borra enseguida. Usa estudios "
    "anonimizados; los datos del hospital, solo dentro del hospital y con la aprobación del "
    "comité de ética."
)

source = st.segmented_control(
    "Origen del estudio",
    ["Ruta en este equipo", "Subir carpeta DICOM", "Subir .mhd y .raw"],
    default="Ruta en este equipo",
    required=True,
    key="analyze_source",
    persist_state="session",
    help="La ruta no copia nada y gasta menos memoria: conviene para estudios grandes.",
)
st.session_state.setdefault("analyze_round", 0)


def new_study():
    """Vacía lo cargado y el resultado anterior para empezar con otro estudio."""
    st.session_state.analyze_round += 1  # una clave nueva deja vacíos los cargadores
    st.session_state.analyze_path = ""
    for key in ("analysis_job", "analyze_series"):  # el volumen anterior ocupa RAM
        st.session_state.pop(key, None)


@st.fragment(run_every="2s")
def analysis_progress(job):
    """Avance del análisis en curso. Al terminar, recarga la página para mostrar el resultado."""
    if job.done:
        st.rerun()
    with st.status(f"Analizando {job.label}: {job.stage}", state="running", expanded=True):
        st.write(f"Lleva {job.elapsed():.0f} s; el detector tarda de 1 a 3 minutos en la GTX 1650.")
        st.write(
            "Puedes cambiar de pestaña: el análisis sigue en este equipo y el resultado te "
            "espera aquí."
        )


def series_for(key: str, find):
    """Series DICOM de la fuente, buscadas una sola vez por fuente."""
    cache = st.session_state.get("analyze_series")
    if not cache or cache[0] != key:
        with st.spinner("Buscando series de TC..."):
            cache = (key, find())
        st.session_state.analyze_series = cache
    return cache[1]


study_id, label, load, series_list = None, None, None, None
if source == "Subir .mhd y .raw":
    files = st.file_uploader(
        "Archivo .mhd y su .raw",
        type=["mhd", "raw"],
        accept_multiple_files=True,
        key=f"analyze_files_{st.session_state.analyze_round}",
        help="Formato MetaImage sin comprimir, como LUNA16 y LNDb.",
    )
    if files:
        study_id = analysis.upload_digest(files)
        label = next((f.name for f in files if f.name.lower().endswith(".mhd")), "estudio subido")

        def load():
            return analysis.volume_from_uploads(files)
elif source == "Subir carpeta DICOM":
    files = st.file_uploader(
        "Carpeta con los cortes DICOM",
        accept_multiple_files="directory",
        key=f"analyze_dicom_{st.session_state.analyze_round}",
        help="Un archivo por corte. Si la carpeta tiene varias series, eliges cuál analizar.",
    )
    if files:
        study_id = analysis.upload_digest(files)
        label = "carpeta subida"
        series_list = series_for(study_id, lambda: dicom.find_series(files))
else:
    path = (
        st.text_input(
            "Ruta de un archivo .mhd o de una carpeta DICOM",
            key="analyze_path",
            persist_state="session",
            placeholder=r"D:\ruta\al\estudio.mhd  o  D:\ruta\a\la\carpeta_dicom",
        )
        .strip()
        .strip('"')
    )
    if path and Path(path).expanduser().is_dir():
        study_id, label = path, Path(path).name
        series_list = series_for(path, lambda: dicom.find_series(dicom.files_in(path)))
    elif path:
        study_id, label = path, Path(path).name

        def load():
            return analysis.volume_from_path(path)


# El análisis corre en un hilo aparte (analysis.AnalysisJob): cambiar de pestaña no lo detiene
job = st.session_state.get("analysis_job")
running = job is not None and not job.done

if study_id or job:
    st.button(
        "Cargar otro estudio",
        icon=":material/restart_alt:",
        on_click=new_study,
        key="analyze_new",
        disabled=running,
        help=(
            "Espera a que termine el análisis en curso."
            if running
            else "Quita el estudio cargado y su resultado para elegir otro."
        ),
    )

if series_list is not None:
    if not series_list:
        st.error("No encontré cortes de TC en DICOM con su posición.", title="Sin series de TC")
        st.stop()
    pick = st.selectbox(
        "Serie",
        range(len(series_list)),
        format_func=lambda i: f"{series_list[i].description} · {series_list[i].slices} cortes",
        key=f"analyze_pick_{study_id}",
        persist_state="session",
    )
    series = series_list[pick]
    study_id = f"{study_id}:{series.uid}"
    label = f"{label} · {series.description}"
    if blocked := analysis.dicom_blocked(series):
        st.error(blocked, title="Estudio sin anonimizar", icon=":material/lock:")
        st.stop()
    if public := privacy.public_dicom_source(series.uid):
        st.info(
            f"Estudio público de **{public}**: su archivo ya lo anonimizó y los campos de "
            "identidad traen valores ficticios. El panel no los muestra ni los guarda.",
            icon=":material/public:",
        )
    elif series.identifiers:
        st.warning(
            "Este estudio conserva campos con datos del paciente: "
            + ", ".join(series.identifiers)
            + ". El panel no los muestra ni los guarda.",
            icon=":material/lock:",
        )

    def load():
        return dicom.read_series(series)


busy = analysis.detector_busy([panel.load_detector_run(n) for n in panel.list_detector_runs()])
busy = busy or analysis.training_busy()
confirm = True
if busy:
    st.info(
        f"La corrida **{busy}** está usando la GPU. Analizar ahora puede quedarse sin "
        "memoria de GPU o RAM y tumbar las dos.",
        icon=":material/memory:",
        title="La GPU está ocupada",
    )
    confirm = st.checkbox("Analizar de todas formas", key="analyze_anyway")

if running:
    analysis_progress(job)
    st.stop()
if study_id and st.button(
    "Analizar", type="primary", icon=":material/radar:", disabled=not confirm, key="analyze_go"
):
    st.session_state.pop("analysis_job", None)  # suelta el volumen anterior antes de leer otro
    job = analysis.AnalysisJob(study_id, label, load)
    st.session_state.analysis_job = job
    analysis_progress(job)
    st.stop()

# Al volver de otra pestaña los cargadores quedan vacíos: se muestra el último resultado
if job is None or (study_id and job.study_id != study_id):
    st.stop()
job.seen = True
if job.error:
    st.error(job.error, title="No se pudo analizar")
    st.stop()
result = job.result
if not study_id:
    st.caption(f"Resultado de **{job.label}**, analizado en esta sesión.")

correction = analysis.load_correction()
with st.container(horizontal=True, vertical_alignment="bottom"):
    corrected = st.toggle(
        "Corregir la posición",
        value=correction is not None,
        disabled=correction is None,
        key="analyze_corrected",
        persist_state="session",
        help=(
            "El modelo publicado corre sus cajas unos 1,8 mm. La corrección se midió en "
            "estudios de entrenamiento de LUNA16 (configs/correccion_monai.json)."
        ),
    )
    threshold = st.slider(
        "Mostrar detecciones con puntaje desde",
        0.0,
        1.0,
        0.5,
        0.05,
        key="analyze_threshold",
        persist_state="session",
    )

detections = result["raw"]
if corrected and correction:
    detections = analysis.apply_correction(detections, correction)
shown = detections[detections["probability"] >= threshold].reset_index(drop=True)

with st.container(horizontal=True):
    st.metric("Detecciones mostradas", f"{len(shown)} de {len(detections)}", border=True)
    st.metric(
        "Puntaje más alto",
        f"{detections['probability'].max():.2f}" if len(detections) else "-",
        border=True,
    )
    st.metric("Tiempo", f"{result['seconds']:.0f} s", border=True)

st.caption(
    "Cada cuadrado es un candidato del detector con su puntaje de 0 a 1. Referencia en el "
    "subconjunto de prueba de LUNA16, con la corrección: desde 0,5 encuentra el 94 % de los "
    "nódulos con 1,1 falsos positivos por estudio; desde 0,9, el 85 % con 0,24. Un puntaje "
    "alto no confirma un nódulo, y en otros hospitales rinde menos (ver LNDb en el README)."
)
if shown.empty:
    st.caption(
        "No hay detecciones sobre el umbral. Baja el umbral para ver candidatos menos seguros."
    )
    st.stop()

marks = analysis.detection_marks(shown)
choice = st.pills(
    "Ir a",
    range(len(shown)),
    format_func=lambda i: marks[i]["text"],
    default=0,
    required=True,
    key=f"analyze_target_{result['id']}_{threshold}",
)
window = st.segmented_control(
    "Ventana",
    list(panel.WINDOWS),
    default="pulmón",
    required=True,
    key="analyze_window",
    persist_state="session",
)
ui.slice_viewer(
    result["volume"],
    marks[choice]["xyz"],
    marks,
    dz_key=f"analyze_dz_{result['id']}_{choice}",
    play_key="analyze_play",
    hu=panel.WINDOWS[window],
)
st.dataframe(
    shown.rename(
        columns={
            "coordX": "x (mm)",
            "coordY": "y (mm)",
            "coordZ": "z (mm)",
            "sizeX": "ancho x",
            "sizeY": "ancho y",
            "sizeZ": "alto z",
            "probability": "puntaje",
        }
    ),
    column_config={
        "puntaje": st.column_config.ProgressColumn("puntaje", min_value=0.0, max_value=1.0)
    },
    alt="Detecciones sobre el umbral, de mayor a menor puntaje, con centro y tamaño en mm",
)
