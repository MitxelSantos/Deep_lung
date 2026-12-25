"""Certificados de prueba para el nodo con TLS: solo para probar en este equipo.

Crea una autoridad de prueba y, firmados por ella, el certificado del nodo (válido para
localhost y 127.0.0.1) y el del PACS simulado. La clave de la autoridad no se guarda: con estos
archivos no se pueden emitir más certificados. Las claves quedan sin contraseña, así que no
sirven para el hospital: allí los emite TI con su propia autoridad (ver docs/datos_clinicos.md).

Uso (PowerShell, en la carpeta del proyecto, con el .venv):
    # Crear los certificados en outputs\\certificados_prueba (fuera de git)
    .venv\\Scripts\\python scripts\\certificados_prueba.py
    $c = "outputs\\certificados_prueba"
    # Nodo con TLS, que además exige el certificado de quien envía
    .venv\\Scripts\\python scripts\\nodo_investigacion.py --tls-cert $c\\nodo.pem `
        --tls-clave $c\\nodo.key --tls-ca-clientes $c\\ca.pem
    # PACS simulado con TLS (en otra terminal, con $c definido también allí)
    .venv\\Scripts\\python scripts\\enviar_dicom.py --eco --tls-ca $c\\ca.pem `
        --tls-cert $c\\cliente.pem --tls-clave $c\\cliente.key
"""

from __future__ import annotations

import argparse
import datetime
import ipaddress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("ca.pem", "nodo.pem", "nodo.key", "cliente.pem", "cliente.key")


def make_test_certificates(
    folder: Path, days: int = 30, node_name: str = "DEEPLUNG", client_name: str = "PACS_SIMULADO"
) -> dict[str, Path]:
    """Escribe los cinco archivos de FILES en ``folder`` y devuelve sus rutas."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.UTC)
    start, end = now - datetime.timedelta(minutes=5), now + datetime.timedelta(days=days)

    def name(common: str) -> x509.Name:
        return x509.Name(
            [
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "deep-lung, solo pruebas"),
                x509.NameAttribute(NameOID.COMMON_NAME, common),
            ]
        )

    def usage(ca: bool) -> x509.KeyUsage:
        return x509.KeyUsage(
            digital_signature=True,
            content_commitment=False,
            key_encipherment=False,
            data_encipherment=False,
            key_agreement=False,
            key_cert_sign=ca,
            crl_sign=ca,
            encipher_only=False,
            decipher_only=False,
        )

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (
        x509.CertificateBuilder()
        .subject_name(name("Autoridad de prueba"))
        .issuer_name(name("Autoridad de prueba"))
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start)
        .not_valid_after(end)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(usage(ca=True), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False)
        .sign(ca_key, hashes.SHA256())
    )

    def leaf(common: str, purpose, alt_names) -> tuple:
        key = ec.generate_private_key(ec.SECP256R1())
        builder = (
            x509.CertificateBuilder()
            .subject_name(name(common))
            .issuer_name(ca.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(start)
            .not_valid_after(end)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(usage(ca=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([purpose]), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False
            )
        )
        if alt_names:
            builder = builder.add_extension(x509.SubjectAlternativeName(alt_names), False)
        return key, builder.sign(ca_key, hashes.SHA256())

    node_key, node = leaf(
        node_name,
        ExtendedKeyUsageOID.SERVER_AUTH,
        [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))],
    )
    client_key, client = leaf(client_name, ExtendedKeyUsageOID.CLIENT_AUTH, [])

    def write_cert(path: Path, cert) -> None:
        path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    def write_key(path: Path, key) -> None:
        path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        path.chmod(0o600)  # en Windows solo quita la escritura a otros; igual va fuera de git

    paths = {n: folder / n for n in FILES}
    write_cert(paths["ca.pem"], ca)
    write_cert(paths["nodo.pem"], node)
    write_key(paths["nodo.key"], node_key)
    write_cert(paths["cliente.pem"], client)
    write_key(paths["cliente.key"], client_key)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--carpeta", type=Path, default=ROOT / "outputs/certificados_prueba", help="destino"
    )
    parser.add_argument("--dias", type=int, default=30, help="validez de los certificados")
    parser.add_argument("--forzar", action="store_true", help="reemplazar los que ya existan")
    args = parser.parse_args()
    if not args.forzar and any((args.carpeta / n).exists() for n in FILES):
        raise SystemExit(f"Ya hay certificados en {args.carpeta}; usa --forzar para reemplazarlos")
    paths = make_test_certificates(args.carpeta, days=args.dias)
    print(f"Certificados de prueba en {args.carpeta}, válidos por {args.dias} días:")
    for name, path in paths.items():
        print(f"  {name:12} {path}")
    print("Solo para pruebas en este equipo: en el hospital los emite TI con su autoridad.")


if __name__ == "__main__":
    main()
