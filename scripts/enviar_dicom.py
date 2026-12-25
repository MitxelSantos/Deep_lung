"""PACS simulado: envía por la red DICOM (C-STORE) los cortes de una o varias carpetas.

Sirve para probar el nodo de investigación (scripts/nodo_investigacion.py) en este equipo con
estudios públicos, como las series de LIDC-IDRI en data/lidc_idri. Envía cada archivo tal como
está guardado, también si viene comprimido. Fuera de un equipo del hospital no envía cortes
que conserven datos del paciente. Sale con código 1 si algún corte no fue aceptado.

Uso (PowerShell, en la carpeta del proyecto, con el nodo ya corriendo):
    # Probar la conexión (C-ECHO)
    .venv\\Scripts\\python scripts\\enviar_dicom.py --eco
    # Enviar una o varias series
    .venv\\Scripts\\python scripts\\enviar_dicom.py data\\lidc_idri\\<serie> data\\lidc_idri\\<otra>
    # Con TLS: la autoridad que firmó al nodo y, si el nodo lo exige, el certificado propio
    # (para probar, scripts\\certificados_prueba.py los crea en outputs\\certificados_prueba)
    .venv\\Scripts\\python scripts\\enviar_dicom.py --eco --tls-ca <ca.pem> `
        --tls-cert <cliente.pem> --tls-clave <cliente.key>
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    from deeplung.node import CALLED_AE, PORT, SIMULATED_PACS

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("carpetas", nargs="*", type=Path, help="carpetas con los DICOM")
    parser.add_argument("--host", default="127.0.0.1", help="dirección del nodo")
    parser.add_argument("--puerto", type=int, default=PORT)
    parser.add_argument("--ae-destino", default=CALLED_AE, help="AE Title del nodo")
    parser.add_argument("--ae-origen", default=SIMULATED_PACS, help="AE Title de este PACS")
    parser.add_argument("--eco", action="store_true", help="solo probar la conexión (C-ECHO)")
    parser.add_argument("--tls-ca", type=Path, help="autoridad que firmó al nodo: activa TLS")
    parser.add_argument("--tls-cert", type=Path, help="certificado propio, si el nodo lo exige")
    parser.add_argument("--tls-clave", type=Path, help="clave privada del certificado propio")
    parser.add_argument(
        "--tls-nombre", help="nombre del nodo en su certificado (por defecto, --host)"
    )
    args = parser.parse_args()
    if bool(args.tls_cert) != bool(args.tls_clave):
        parser.error("--tls-cert y --tls-clave van juntos")
    if args.tls_cert and not args.tls_ca:
        parser.error("--tls-cert necesita --tls-ca")
    if not args.eco and not args.carpetas:
        parser.error("indica al menos una carpeta, o --eco para probar la conexión")

    from deeplung.data.dicom import files_in
    from deeplung.data.privacy import hospital_site
    from deeplung.node import client_tls, echo, read_headers, send_files
    from deeplung.progress import console, make_progress

    logging.getLogger("pynetdicom").setLevel(logging.ERROR)
    target = f"{args.ae_destino} en {args.host}:{args.puerto}"
    tls = None
    if args.tls_ca:
        try:
            context = client_tls(args.tls_ca, args.tls_cert, args.tls_clave)
        except (OSError, ValueError) as error:  # ssl.SSLError deriva de OSError
            raise SystemExit(f"No pude cargar los certificados TLS: {error}") from None
        tls = (context, args.tls_nombre or args.host)
        target += " con TLS"
    if args.eco:
        ok = echo(args.host, args.puerto, args.ae_destino, args.ae_origen, tls=tls)
        console.print(f"C-ECHO a {target}: {'responde' if ok else 'no responde o rechaza'}")
        sys.exit(0 if ok else 1)

    files = [path for folder in args.carpetas for path in files_in(folder)]
    with make_progress() as progress:
        task = progress.add_task("leyendo cabeceras", total=len(files), info="")
        headers = read_headers(files, on_read=lambda: progress.advance(task))
    if not headers:
        raise SystemExit("No hay archivos DICOM en esas carpetas")
    if not hospital_site():
        identified = sum(h[3] for h in headers)
        if identified:
            raise SystemExit(
                f"{identified} cortes conservan datos del paciente. Fuera de un equipo del "
                "hospital solo se envían estudios anonimizados o públicos."
            )

    statuses: Counter = Counter()

    def sent(state: str) -> None:
        statuses[state] += 1
        progress.update(task, advance=1, info=", ".join(f"{k}: {n}" for k, n in statuses.items()))

    with make_progress() as progress:
        task = progress.add_task(f"enviando a {args.ae_destino}", total=len(headers), info="")
        try:
            send_files(
                headers,
                args.host,
                args.puerto,
                args.ae_destino,
                args.ae_origen,
                on_sent=sent,
                tls=tls,
            )
        except ConnectionError as error:
            raise SystemExit(str(error)) from None
    console.print(
        f"{len(headers)} cortes enviados a {target}: "
        + ", ".join(f"{n} {state}" for state, n in statuses.items())
    )
    sys.exit(0 if set(statuses) == {"aceptado"} else 1)


if __name__ == "__main__":
    main()
