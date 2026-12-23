"""Analizar un estudio nuevo: detector de MONAI con la corrección de posición, en este equipo."""

import hashlib

import streamlit as st

from deeplung import analysis, panel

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
    ["Ruta en este equipo", "Subir archivos"],
    default="Ruta en este equipo",
    required=True,
    key="analyze_source",
    help="La ruta no copia nada y gasta menos memoria: conviene para estudios grandes.",
)

study_id, load = None, None
if source == "Subir archivos":
    files = st.file_uploader(
        "Archivo .mhd y su .raw",
        type=["mhd", "raw"],
        accept_multiple_files=True,
        key="analyze_files",
        help="Formato MetaImage sin comprimir, como LUNA16 y LNDb. DICOM todavía no.",
    )
    if files:
        digest = hashlib.sha256()
        for f in sorted(files, key=lambda f: f.name):
            digest.update(f"{f.name}:{f.size}".encode())
        study_id = digest.hexdigest()

        def load():
            return analysis.volume_from_uploads(files)
else:
    path = (
        st.text_input(
            "Ruta del archivo .mhd",
            key="analyze_path",
            placeholder=r"D:\ruta\al\estudio.mhd",
        )
        .strip()
        .strip('"')
    )
    if path:
        study_id = path

        def load():
            return analysis.volume_from_path(path)


busy = analysis.detector_busy([panel.load_detector_run(n) for n in panel.list_detector_runs()])
confirm = True
if busy:
    st.info(
        f"La corrida **{busy}** está usando el detector. Analizar ahora puede quedarse sin "
        "memoria de GPU o RAM y tumbar las dos.",
        icon=":material/memory:",
        title="El detector está ocupado",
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
volume = result["volume"]
step = float(volume.spacing[2])
with st.container(horizontal=True, vertical_alignment="bottom"):
    window = st.segmented_control(
        "Ventana", list(panel.WINDOWS), default="pulmón", required=True, key="analyze_window"
    )
    slices = st.slider(
        "Cortes desde el centro",
        -15,
        15,
        0,
        key=f"analyze_dz_{choice}",
        help=f"Cada corte son {step:.2f} mm.",
    )
target = marks[choice]["xyz"]
dz, hu = slices * step, panel.WINDOWS[window]
full, zoom = st.columns([3, 2])
full.image(
    panel.render_slice(volume, target, marks, scale=2, window=hu, dz_mm=dz),
    caption=f"Corte axial en z = {target[2] + dz:.1f} mm ({dz:+.1f} mm del centro)",
    alt=f"Corte axial completo a {dz:+.1f} mm de la detección {choice + 1}",
)
zoom.image(
    panel.render_slice(volume, target, marks, half_mm=25, scale=6, window=hu, dz_mm=dz),
    caption="Acercamiento de 50 mm",
    alt=f"Acercamiento de 50 mm alrededor de la detección {choice + 1}",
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
