import pandas as pd
import streamlit as st

from deeplung import panel

runs = panel.list_runs()
if not runs:
    st.info(
        "Entrena con python -m deeplung.train configs\\... y aquí aparecerán sus curvas.",
        title="Todavía no hay corridas",
    )
    st.stop()

name = st.selectbox("Corrida", runs, key="training_run", bind="query-params")
# Una corrida con metrics.json ya terminó: se deja de releer cada 5 segundos
already_finished = panel.load_run(name).metrics is not None
st.caption("Corrida terminada." if already_finished else "Se actualiza sola cada 5 segundos.")


def line_chart(df: pd.DataFrame, columns: list[str], y_name: str, alt: str, y_range=None):
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
            "dataset": {"source": df[["epoch", *columns]]},
            "xAxis": {"type": "value", "name": "época", "minInterval": 1},
            "yAxis": {"type": "value", "name": y_name, **(y_range or {})},
            "series": [
                {"type": "line", "name": c, "showSymbol": False, "encode": {"x": "epoch", "y": c}}
                for c in columns
            ],
        },
        height=300,
        alt=alt,
    )


@st.fragment(run_every=None if already_finished else "5s")
def live():
    run = panel.load_run(name)
    if not run.histories:
        st.caption("Cargando cubos; la primera época aparece en unos segundos.")
        return

    fold = run.current_fold
    last = run.histories[max(run.histories)].iloc[-1]
    best_auc = max(float(h["val_auc"].max()) for h in run.histories.values())
    with st.container(horizontal=True):
        st.metric(
            "Fold",
            "terminado" if run.metrics else f"{(fold or 0) + 1} de {run.n_folds}",
            border=True,
        )
        st.metric("Época", int(last["epoch"]), border=True)
        st.metric("Pérdida de validación", f"{last['val_loss']:.3f}", border=True)
        st.metric("Mejor AUC de validación", f"{best_auc:.3f}", border=True)
    done_epochs = sum(len(h) for h in run.histories.values())
    expected = run.n_folds * int(run.config.get("max_epochs", 60))
    st.progress(
        1.0 if run.metrics else min(done_epochs / expected, 1.0),
        text="Terminada" if run.metrics else "Avance (máximo; la parada temprana lo acorta)",
    )

    folds = sorted(run.histories)
    shown = st.segmented_control(
        "Fold",
        folds,
        format_func=lambda k: f"fold {k + 1}",
        default=folds[-1],
        required=True,
        key=f"fold_{name}",
    )
    history = run.histories[shown]
    left, right = st.columns(2)
    with left.card("Pérdida", icon=":material/trending_down:", caption=f"fold {shown + 1}"):
        line_chart(
            history.rename(columns={"train_loss": "entrenamiento", "val_loss": "validación"}),
            ["entrenamiento", "validación"],
            "pérdida",
            alt=(
                f"Pérdida del fold {shown + 1}: entrenamiento {history['train_loss'].iloc[-1]:.3f}"
                f", validación {history['val_loss'].iloc[-1]:.3f} en la última época"
            ),
        )
    wide = pd.concat(
        [h.set_index("epoch")["val_auc"].rename(f"fold {k + 1}") for k, h in run.histories.items()],
        axis=1,
    ).reset_index()
    with right.card("AUC de validación", icon=":material/insights:", caption="Todos los folds"):
        line_chart(
            wide,
            [c for c in wide.columns if c != "epoch"],
            "AUC",
            alt=f"AUC de validación por época; la mejor hasta ahora es {best_auc:.3f}",
            y_range={"min": 0.5, "max": 1},
        )

    if run.metrics:
        m = run.metrics["all"]
        low, high = m["auc_ci95"]
        st.subheader("Resultado de prueba", anchor=False)
        with st.container(horizontal=True):
            st.metric(
                "AUC", f"{m['auc']:.3f}", border=True, help=f"IC 95 %: {low:.3f} a {high:.3f}"
            )
            st.metric("Exactitud", f"{m['accuracy']:.1%}", border=True)
            st.metric("Sensibilidad", f"{m['sensitivity']:.1%}", border=True)
            st.metric("Especificidad", f"{m['specificity']:.1%}", border=True)


live()

st.subheader("Comparación de corridas", anchor=False)
st.dataframe(
    panel.runs_table(),
    hide_index=True,
    column_config={
        "AUC": st.column_config.NumberColumn(format="%.3f"),
        "exactitud": st.column_config.NumberColumn(format="percent"),
        "AUC LUNA16": st.column_config.NumberColumn(format="%.3f"),
        "AUC LNDb": st.column_config.NumberColumn(format="%.3f"),
    },
    alt="Métricas de prueba de cada corrida de clasificación",
)
