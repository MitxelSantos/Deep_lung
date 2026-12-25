"""Nodo de investigación: lo que recibe por la red DICOM, lo que analiza y sus resultados.

Lee la carpeta del nodo (outputs/nodo*), que solo tiene seudónimos y conteos: el nodo borra los
DICOM al analizarlos. Ver scripts/nodo_investigacion.py y docs/datos_clinicos.md.
"""

import pandas as pd
import streamlit as st

from deeplung import panel

DETECTION_COLUMNS = {
    "coordX": "x (mm)",
    "coordY": "y (mm)",
    "coordZ": "z (mm)",
    "sizeX": "ancho x",
    "sizeY": "ancho y",
    "sizeZ": "alto z",
    "probability": "puntaje",
}

st.caption(
    "Modo silencioso: el nodo recibe copias de TC ya anonimizadas, corre el detector y no "
    "devuelve nada al PACS ni al radiólogo. Aquí solo hay seudónimos y conteos. Herramienta de "
    "investigación, no es un dispositivo médico."
)

nodes = panel.list_nodes()
if not nodes:
    st.info(
        "Arranca el nodo en PowerShell con `.venv\\Scripts\\python scripts\\nodo_investigacion.py`"
        " (o `docker compose up nodo`) y envíale una serie pública con "
        "`scripts\\enviar_dicom.py`. Aquí aparecerá lo que recibe.",
        title="Todavía no hay un nodo",
        icon=":material/lan:",
    )
    st.stop()

name = st.selectbox(
    "Carpeta del nodo",
    nodes,
    key="node_folder",
    bind="query-params",
    help="Carpetas outputs/nodo*: la de uso normal (nodo) y las de las pruebas.",
)
# Con el nodo detenido no hace falta releer tan seguido; al arrancarlo se nota en 15 s
alive = panel.load_node(name).alive
st.caption(
    "Se actualiza sola cada 3 segundos."
    if alive
    else "El nodo no está corriendo; se revisa cada 15 segundos."
)


def show_result(row: pd.Series) -> None:
    """Detalle de un análisis: formato, tomógrafo y detecciones (ya no hay imágenes)."""
    st.subheader(f"Serie {row.seudonimo}", anchor=False)
    result = panel.node_result(name, row.seudonimo, row.completada)
    if result is None:
        st.caption("No encontré el resultado de este análisis en la carpeta resultados.")
        return
    if result["estado"] != "analizada":
        st.error(result.get("motivo") or "Error sin detalle", title="No se pudo analizar")
        return
    spacing = result.get("espaciado_mm") or []
    facts = [
        f"{result['cortes']} cortes",
        ", ".join(result.get("sintaxis", [])),
        f"{result.get('fabricante', '')} {result.get('modelo', '')}".strip(),
        "vóxel de " + " x ".join(f"{v:g}" for v in spacing) + " mm" if spacing else "",
        f"{result['segundos']:.0f} s",
    ]
    st.caption(" · ".join(f for f in facts if f))
    detections = pd.DataFrame(result.get("detecciones", []))
    if detections.empty:
        st.caption("El detector no encontró candidatos en esta serie.")
        return
    st.dataframe(
        detections.rename(columns=DETECTION_COLUMNS),
        hide_index=True,
        column_config={
            "puntaje": st.column_config.ProgressColumn("puntaje", min_value=0.0, max_value=1.0)
        },
        alt=f"Detecciones de la serie {row.seudonimo}, de mayor a menor puntaje, en mm",
    )
    st.caption(
        "Centros en mm (LPS), con la corrección de posición."
        if result.get("correccion")
        else "Centros en mm (LPS), sin la corrección de posición."
    )


@st.fragment(run_every="3s" if alive else "15s")
def live() -> None:
    node = panel.load_node(name)
    status = node.status or {}
    log = node.log
    analyzed = log[log["estado"] == "analizada"]

    if node.alive:
        st.success(
            f"Nodo **{status['ae_title']}** activo en el puerto {status['puerto']}. Acepta a "
            f"{', '.join(status['permitidos'])} y da una serie por completa tras "
            f"{status['espera_s']:.0f} s sin cortes nuevos. Conexión: "
            f"{status.get('tls', 'sin cifrar')}.",
            icon=":material/lan:",
        )
    elif node.status:
        st.warning(
            f"Nodo detenido. Última señal {panel.age(status['actualizado'])}.",
            icon=":material/power_off:",
        )
    else:
        st.info(
            "Esta carpeta no tiene estado en vivo: la escribió una versión anterior del nodo. "
            "Se muestra lo que quedó en disco.",
            icon=":material/folder_open:",
        )

    counts = status.get("conteos", {})
    rejected = sum(n for k, n in counts.items() if k.startswith("rechazados"))
    with st.container(horizontal=True):
        st.metric("Series analizadas", len(analyzed), border=True)
        st.metric("Con error", int((log["estado"] != "analizada").sum()), border=True)
        st.metric(
            "Tiempo medio por serie",
            panel.format_duration(analyzed["segundos"].mean()) if len(analyzed) else "-",
            border=True,
        )
        st.metric(
            "Cortes rechazados",
            rejected if node.status else "-",
            border=True,
            help="En la ejecución actual del nodo, o en la última si está detenido.",
        )

    if node.alive and status.get("analizando"):
        current = status["analizando"]
        st.info(
            f"Analizando la serie **{current['serie']}** desde hace {current['desde_s']:.0f} s.",
            icon=":material/radar:",
        )

    st.subheader("En recepción", anchor=False)
    if node.alive:
        pending = pd.DataFrame(
            status.get("pendientes", []), columns=["serie", "cortes", "sin_cortes_s"]
        )
    else:
        pending = pd.DataFrame(node.reception, columns=["serie", "cortes"])
    if pending.empty:
        st.caption("Nada en recepción.")
    else:
        st.dataframe(
            pending.rename(columns={"sin_cortes_s": "segundos sin cortes nuevos"}),
            hide_index=True,
            alt="Series que el nodo está recibiendo, con sus cortes",
        )
        if not node.alive:
            st.caption("Quedaron en disco: se analizan al volver a arrancar el nodo.")

    reasons = {k: n for k, n in counts.items() if k != "recibidos"}
    if reasons:
        st.subheader("Rechazados y descartados", anchor=False)
        st.dataframe(
            pd.DataFrame({"motivo": list(reasons), "cortes": list(reasons.values())}),
            hide_index=True,
            alt="Cortes que el nodo no guardó, por motivo",
        )

    st.subheader("Resultados", anchor=False)
    if log.empty:
        st.caption("Todavía no analizó ninguna serie.")
        return
    table = log.assign(completada=log["completada"].str.replace("T", " ").str.slice(0, 19))
    event = st.dataframe(
        table[
            [
                "completada",
                "seudonimo",
                "cortes",
                "estado",
                "detecciones",
                "detecciones_05",
                "segundos",
                "motivo",
            ]
        ],
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"node_results_{name}",
        column_config={
            "seudonimo": "seudónimo",
            "detecciones_05": st.column_config.NumberColumn("con 0,5 o más"),
            "segundos": st.column_config.NumberColumn("segundos", format="%.0f"),
        },
        alt="Análisis del nodo, del más reciente al más antiguo",
    )
    st.caption("Elige una fila para ver sus detecciones; sin elegir, se muestra la más reciente.")
    rows = event.selection.rows
    show_result(log.iloc[rows[0] if rows else 0])


live()
