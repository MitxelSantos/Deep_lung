"""Panel en vivo de deep-lung.

Uso (PowerShell, en la carpeta del proyecto):
    streamlit run app\\streamlit_app.py
"""

import streamlit as st

from deeplung import recarga

# Streamlit no recarga src/deeplung por sí solo: sin esto, un panel abierto falla al usar una
# función agregada después de abrirlo. Al recargar se vacían las cachés, que podían guardar
# objetos de la versión anterior.
if recarga.reload_if_changed():
    st.cache_data.clear()
    st.cache_resource.clear()

st.set_page_config(page_title="deep-lung", page_icon=":material/pulmonology:", layout="wide")

analyze_page = st.Page(
    "app_pages/analizar.py",
    title="Analizar estudio",
    icon=":material/biotech:",
    help=(
        "Corre el detector sobre un estudio nuevo (.mhd o carpeta DICOM) en este equipo y "
        "muestra los candidatos. Solo para investigación."
    ),
)


@st.fragment(run_every="3s")
def analysis_notice():
    """En las otras pestañas: el análisis sigue en segundo plano, o ya terminó."""
    job = st.session_state.get("analysis_job")
    if job is None or job.seen:
        return
    if not job.done:
        st.info(
            f"Analizando **{job.label}** en segundo plano: {job.stage} ({job.elapsed():.0f} s).",
            icon=":material/hourglass_top:",
        )
        return
    if not job.notified:
        job.notified = True
        st.toast("Terminó el análisis del estudio", icon=":material/task_alt:")
    with st.container(horizontal=True, vertical_alignment="center"):
        if job.error:
            st.warning(f"No se pudo analizar **{job.label}**.", icon=":material/error:")
        else:
            st.success(f"Terminó el análisis de **{job.label}**.", icon=":material/task_alt:")
        st.page_link(analyze_page, label="Ver el resultado", icon=":material/arrow_forward:")


page = st.navigation(
    [
        # Primero el uso del panel; después el seguimiento del trabajo
        analyze_page,
        st.Page(
            "app_pages/nodo.py",
            title="Nodo de investigación",
            icon=":material/lan:",
            help=(
                "Lo que el nodo recibe por la red DICOM en modo silencioso, lo que analiza y "
                "sus resultados, en vivo. Solo seudónimos y conteos."
            ),
        ),
        st.Page(
            "app_pages/detector.py",
            title="Evaluación del detector",
            icon=":material/radar:",
            help=(
                "Avance y resultado del detector sobre LUNA16 o LNDb: estudios hechos, FROC, "
                "sensibilidad por tamaño y un visor con nódulos anotados y detecciones."
            ),
        ),
        st.Page(
            "app_pages/entrenamiento.py",
            title="Entrenamiento",
            icon=":material/model_training:",
            help=(
                "Curvas de pérdida y AUC por época de cada corrida de clasificación, "
                "en vivo mientras entrena, y la comparación entre corridas."
            ),
        ),
    ],
    position="top",
)
st.title(page.title, icon=page.icon, anchor=False)
if page.title != analyze_page.title and "analysis_job" in st.session_state:
    analysis_notice()
page.run()
