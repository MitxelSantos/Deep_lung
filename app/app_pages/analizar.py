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
    help="La ruta no copia nada y gasta menos memoria: conviene para estudios grandes.",
)
st.session_state.setdefault("analyze_round", 0)


def new_study():
    """Vacía lo cargado y el resultado anterior para empezar con otro estudio."""
    st.session_state.analyze_round += 1  # una clave nueva deja vacíos los cargadores
    st.session_state.analyze_path = ""
    for key in ("analysis", "analyze_series"):  # el volumen anterior ocupa RAM
        st.session_state.pop(key, None)


def series_for(key: str, find):
    """Series DICOM de la fuente, buscadas una sola vez por fuente."""
    cache = st.session_state.get("analyze_series")
    if not cache or cache[0] != key:
        with st.spinner("Buscando series de TC..."):
            cache = (key, find())
        st.session_state.analyze_series = cache
    return cache[1]


study_id, load, series_list = None, None, None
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
        series_list = series_for(study_id, lambda: dicom.find_series(files))
else:
    path = (
        st.text_input(
            "Ruta de un archivo .mhd o de una carpeta DICOM",
            key="analyze_path",
            placeholder=r"D:\ruta\al\estudio.mhd  o  D:\ruta\a\la\carpeta_dicom",
        )
        .strip()
        .strip('"')
    )
    if path and Path(path).expanduser().is_dir():
        study_id = path
        series_list = series_for(path, lambda: dicom.find_series(dicom.files_in(path)))
    elif path:
        study_id = path

        def load():
            return analysis.volume_from_path(path)


if study_id:
    st.button(
        "Cargar otro estudio",
        icon=":material/restart_alt:",
        on_click=new_study,
        key="analyze_new",
        help="Quita el estudio cargado y su resultado para elegir otro.",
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
    )
    series = series_list[pick]
    study_id = f"{study_id}:{series.uid}"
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

result = st.session_state.get("analysis")
if study_id and st.button(
    "Analizar", type="primary", icon=":material/radar:", disabled=not confirm, key="analyze_go"
):
    with st.status("Analizando el estudio...", expanded=True) as status:
        try:
            st.write("Leyendo el volumen")
            volume = load()
            st.write("Buscando nódulos (de 1 a 3 minutos en la GTX 1650)")
            detections, seconds = analysis.run_detection(volume)
        except (ValueError, FileNotFoundError, KeyError) as error:
            status.update(label="No se pudo analizar", state="error")
            st.error(str(error))
            st.stop()
        status.update(label=f"Listo en {seconds:.0f} s", state="complete", expanded=False)
    result = {"id": study_id, "volume": volume, "raw": detections, "seconds": seconds}
    st.session_state.analysis = result

if not result or result["id"] != study_id:
    st.stop()

correction = analysis.load_correction()
with st.container(horizontal=True, vertical_alignment="bottom"):
    corrected = st.toggle(
        "Corregir la posición",
        value=correction is not None,
        disabled=correction is None,
        key="analyze_corrected",
        help=(
            "El modelo publicado corre sus cajas unos 1,8 mm. La corrección se midió en "
            "estudios de entrenamiento de LUNA16 (configs/correccion_monai.json)."
        ),
    )
    threshold = st.slider(
        "Mostrar detecciones con puntaje desde", 0.0, 1.0, 0.5, 0.05, key="analyze_threshold"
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
    "Ventana", list(panel.WINDOWS), default="pulmón", required=True, key="analyze_window"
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
