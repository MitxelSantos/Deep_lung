"""Panel en vivo de deep-lung.

Uso (PowerShell, en la carpeta del proyecto):
    streamlit run app\\streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="deep-lung", page_icon=":material/pulmonology:", layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/detector.py",
            title="Detector en vivo",
            icon=":material/radar:",
            help=(
                "Avance del detector sobre un subconjunto de LUNA16: estudios hechos, FROC "
                "parcial y un visor de cortes con nódulos anotados y detecciones."
            ),
        ),
        st.Page(
            "app_pages/analizar.py",
            title="Analizar estudio",
            icon=":material/biotech:",
            help=(
                "Corre el detector sobre un estudio nuevo (.mhd y .raw) en este equipo y "
                "muestra los candidatos. Solo para investigación."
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
