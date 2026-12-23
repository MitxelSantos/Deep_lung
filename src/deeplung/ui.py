"""Piezas de Streamlit que comparten las páginas del panel."""

from __future__ import annotations

import streamlit as st

from deeplung import panel

PLAY_SECONDS = 0.4  # un corte cada 0,4 s mientras se reproduce


def slice_viewer(volume, target_xyz, marks, *, dz_key: str, play_key: str, hu, limit: int = 15):
    """Corte completo y acercamiento, con botones de corte anterior y siguiente y reproducción.

    Va dentro de un fragmento: los botones y la reproducción solo redibujan el visor, no la
    página. Al reproducir recorre de -limit a +limit cortes del centro y vuelve a empezar.
    """
    playing = bool(st.session_state.get(play_key))

    def shift(delta: int) -> None:
        value = st.session_state.get(dz_key, 0) + delta
        st.session_state[dz_key] = max(-limit, min(limit, value))

    def toggle() -> None:
        st.session_state[play_key] = not playing

    @st.fragment(run_every=PLAY_SECONDS if playing else None)
    def body():
        st.session_state.setdefault(dz_key, 0)
        if st.session_state.get(play_key):
            value = st.session_state[dz_key] + 1
            st.session_state[dz_key] = -limit if value > limit else value
        step = float(volume.spacing[2])
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.button(
                "",
                icon=":material/chevron_left:",
                key=f"{dz_key}_prev",
                help="Corte anterior",
                on_click=shift,
                args=(-1,),
                disabled=playing,
            )
            st.slider(
                "Cortes desde el centro",
                -limit,
                limit,
                key=dz_key,
                disabled=playing,
                help=f"Cada corte son {step:.2f} mm. Sirve para ver dónde empieza y termina "
                "la marca.",
            )
            st.button(
                "",
                icon=":material/chevron_right:",
                key=f"{dz_key}_next",
                help="Corte siguiente",
                on_click=shift,
                args=(1,),
                disabled=playing,
            )
            if st.button(
                "Pausa" if playing else "Reproducir",
                icon=":material/pause:" if playing else ":material/play_arrow:",
                key=f"{play_key}_button",
                on_click=toggle,
            ):
                st.rerun()  # la página entera, para que el fragmento cambie su intervalo
        dz = st.session_state[dz_key] * step
        full, zoom = st.columns([3, 2])
        full.image(
            panel.render_slice(volume, target_xyz, marks, scale=2, window=hu, dz_mm=dz),
            caption=f"Corte axial en z = {target_xyz[2] + dz:.1f} mm ({dz:+.1f} mm del centro)",
            alt=f"Corte axial completo a {dz:+.1f} mm del centro de la marca elegida",
        )
        zoom.image(
            panel.render_slice(volume, target_xyz, marks, half_mm=25, scale=6, window=hu, dz_mm=dz),
            caption="Acercamiento de 50 mm",
            alt=f"Acercamiento de 50 mm a {dz:+.1f} mm del centro de la marca elegida",
        )

    body()
