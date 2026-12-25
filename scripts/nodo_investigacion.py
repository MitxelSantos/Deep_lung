"""Nodo de investigación en modo silencioso: recibe TC por la red DICOM y las analiza.

El PACS envía copias de las series de tórax (C-STORE). Cuando una serie pasa --espera segundos
sin cortes nuevos se da por completa, se corre el detector y el resultado queda en
outputs/nodo/resultados (un JSON por serie, con seudónimo) y en outputs/nodo/registro.csv.
Nada vuelve al PACS ni al radiólogo. Es software de investigación, no un dispositivo médico.

Por defecto escucha solo en este equipo (127.0.0.1) y acepta solo al PACS simulado de
scripts/enviar_dicom.py. Rechaza siempre los cortes que conservan datos del paciente: en el
hospital, el anonimizador va antes del nodo. Ver docs/datos_clinicos.md.

Prueba en este equipo (PowerShell, en la carpeta del proyecto, con el .venv):
    # Terminal 1: arrancar el nodo (Ctrl+C para detenerlo; lo pendiente se retoma al volver)
    .venv\\Scripts\\python scripts\\nodo_investigacion.py
    # Terminal 2: el PACS simulado le envía una serie pública de LIDC-IDRI
    .venv\\Scripts\\python scripts\\enviar_dicom.py data\\lidc_idri\\<carpeta de la serie>

En el hospital, solo con el aval: --direccion con la IP del nodo, --permitidos con el AE Title
del anonimizador que le reenvía los estudios, el firewall abierto solo para esa IP y TLS con
certificados de la autoridad del hospital (--tls-cert, --tls-clave y --tls-ca-clientes, para
exigir el certificado del anonimizador). Para probar TLS aquí: scripts/certificados_prueba.py.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def view(node):
    """Lo que el nodo tiene en recepción, lo que analiza y sus últimos resultados."""
    from rich.console import Group
    from rich.table import Table

    snapshot = node.snapshot()
    reception = Table(title="En recepción", title_justify="left", expand=True)
    for column in ("Serie", "Cortes", "Último corte"):
        reception.add_column(column)
    for key, received, idle in snapshot["pendientes"]:
        reception.add_row(key, str(received), f"hace {idle:.0f} s")
    if not snapshot["pendientes"]:
        reception.add_row("[dim]esperando estudios[/]", "", "")

    results = Table(title="Últimos resultados", title_justify="left", expand=True)
    for column in ("Serie", "Estado", "Cortes", "Detecciones", "Con 0,5 o más", "Tiempo"):
        results.add_column(column)
    for r in node.recent:
        detections = r.get("detecciones", [])
        results.add_row(
            r["seudonimo"],
            r["estado"] if r["estado"] == "analizada" else f"[red]{r['estado']}[/]",
            str(r["cortes"]),
            str(len(detections)),
            str(sum(d["probability"] >= 0.5 for d in detections)),
            f"{r['segundos']:.0f} s",
        )
    lines = []
    if snapshot["analizando"]:
        key, seconds = snapshot["analizando"]
        lines.append(f"[bold cyan]Analizando {key}[/] desde hace {seconds:.0f} s")
    counts = snapshot["conteos"]
    if counts:
        lines.append(" · ".join(f"{name}: {n}" for name, n in sorted(counts.items())))
    return Group(reception, results, *lines)


def main() -> None:
    from deeplung.node import CALLED_AE, PORT, SIMULATED_PACS

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--carpeta", type=Path, default=ROOT / "outputs/nodo", help="del nodo")
    parser.add_argument(
        "--direccion", default="127.0.0.1", help="IP donde escucha (127.0.0.1: solo este equipo)"
    )
    parser.add_argument("--puerto", type=int, default=PORT)
    parser.add_argument("--ae", default=CALLED_AE, help="AE Title del nodo")
    parser.add_argument(
        "--permitidos",
        nargs="+",
        default=[SIMULATED_PACS],
        help="AE Title de quienes pueden enviar (el anonimizador o el PACS)",
    )
    parser.add_argument(
        "--espera", type=float, default=30.0, help="segundos sin cortes nuevos para dar la serie"
    )
    parser.add_argument(
        "--conservar-dicom", action="store_true", help="no borrar los DICOM tras analizarlos"
    )
    parser.add_argument("--sin-correccion", action="store_true", help="no corregir la posición")
    parser.add_argument("--roi", type=int, nargs=3, default=[192, 192, 80], help="ventana")
    parser.add_argument("--min-libre-gb", type=float, default=2.0, help="espacio mínimo en disco")
    parser.add_argument("--tls-cert", type=Path, help="certificado del nodo (PEM): activa TLS")
    parser.add_argument("--tls-clave", type=Path, help="clave privada del certificado del nodo")
    parser.add_argument(
        "--tls-ca-clientes",
        type=Path,
        help="autoridad que firma a quienes envían: exige su certificado (TLS mutuo)",
    )
    args = parser.parse_args()
    if bool(args.tls_cert) != bool(args.tls_clave):
        parser.error("--tls-cert y --tls-clave van juntos")
    if args.tls_ca_clientes and not args.tls_cert:
        parser.error("--tls-ca-clientes necesita --tls-cert y --tls-clave")
    for title in (args.ae, *args.permitidos):
        if not 0 < len(title) <= 16:
            parser.error(f"«{title}»: un AE Title tiene de 1 a 16 caracteres")

    from rich.live import Live

    from deeplung import analysis
    from deeplung.node import Node, NodeConfig, accepted_syntaxes, analyze_files, server_tls
    from deeplung.progress import console, keep_awake

    # MONAI importa MLflow, que si no imprime un aviso para asistentes de código
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # Solo errores: con niveles más detallados pynetdicom escribe el contenido de los DICOM
    logging.getLogger("pynetdicom").setLevel(logging.ERROR)
    if not analysis.WEIGHTS.exists():
        raise SystemExit(f"Faltan los pesos del detector en {analysis.WEIGHTS}")
    correction = None if args.sin_correccion else analysis.load_correction()
    roi = tuple(args.roi)
    node = Node(
        NodeConfig(
            folder=args.carpeta,
            ae_title=args.ae,
            allowed_callers=tuple(args.permitidos),
            quiet=args.espera,
            keep_dicom=args.conservar_dicom,
            min_free_gb=args.min_libre_gb,
        ),
        analyzer=lambda files: analyze_files(files, roi=roi),
        correction=correction,
        on_event=lambda message: console.log(message),
    )

    def stop(signum, frame):  # docker stop manda SIGTERM: se trata igual que Ctrl+C
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    tls = None
    if args.tls_cert:
        try:
            tls = server_tls(args.tls_cert, args.tls_clave, args.tls_ca_clientes)
        except (OSError, ValueError) as error:  # ssl.SSLError deriva de OSError
            raise SystemExit(f"No pude cargar los certificados TLS: {error}") from None
    server = node.serve(args.direccion, args.puerto, tls=tls)
    stop_status = node.start_status(port=args.puerto)  # lo lee la página «Nodo» del panel
    console.print(
        f"[bold]Nodo {args.ae}[/] escuchando en {args.direccion}:{args.puerto}; acepta a "
        f"{', '.join(args.permitidos)}.\n"
        f"Formatos sin pérdida aceptados: {len(accepted_syntaxes())}. Serie completa tras "
        f"{args.espera:.0f} s sin cortes. Corrección de posición: "
        f"{'sí' if correction else 'no'}. Rechaza estudios sin anonimizar.\n"
        f"Conexión: {node.tls}.\n"
        f"Resultados en {args.carpeta}. Ctrl+C para detener."
    )
    if tls is None and args.direccion != "127.0.0.1":
        console.print(
            "[yellow]Escucha en la red sin cifrar: en el hospital usa --tls-cert, --tls-clave "
            "y --tls-ca-clientes.[/]"
        )
    try:
        with (
            keep_awake(),
            Live(get_renderable=lambda: view(node), console=console, refresh_per_second=1),
        ):
            while True:
                node.process_ready()
                time.sleep(1)
    except KeyboardInterrupt:
        console.print("Nodo detenido. Lo que quedó pendiente se analiza al volver a arrancarlo.")
    finally:
        server.shutdown()
        stop_status()


if __name__ == "__main__":
    main()
