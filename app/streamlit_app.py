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

page = st.navigation(
    [
        # Primero el uso del panel; después el seguimiento del trabajo
        st.Page(
            "app_pages/analizar.py",
            title="Analizar estudio",
            icon=":material/biotech:",
            help=(
                "Corre el detector sobre un estudio nuevo (.mhd o carpeta DICOM) en este "
                "equipo y muestra los candidatos. Solo para investigación."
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
page.run()
