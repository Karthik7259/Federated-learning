"""Generate self-signed TLS certs for the Flower gRPC server.

Produces:
  backend/certs/ca.crt       — self-signed root CA
  backend/certs/ca.key       — CA private key
  backend/certs/server.crt   — server leaf cert signed by the CA
  backend/certs/server.key   — server leaf key

The leaf cert is issued for CN=flower-server with subjectAltName DNS entries
for `flower-server`, `localhost`, `127.0.0.1`, so clients can verify it
whether they dial by Docker service name or localhost.

Usage:
    PYTHONPATH=backend python -m scripts.gen_certs
    # or, from repo root:
    python backend/scripts/gen_certs.py
"""
from __future__ import annotations

import datetime
import ipaddress
import os
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


def _rsa_key(bits: int = 2048):
    return rsa.generate_private_key(public_exponent=65537, key_size=bits)


def _save_pem_cert(cert: x509.Certificate, path: Path) -> None:
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def _save_pem_key(key, path: Path) -> None:
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )


def generate(out_dir: str | Path = "backend/certs", days_valid: int = 365) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    now = datetime.datetime.now(datetime.timezone.utc)
    not_before = now - datetime.timedelta(minutes=5)
    not_after = now + datetime.timedelta(days=days_valid)

    # ---------- CA
    ca_key = _rsa_key()
    ca_name = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Federated IDS"),
        x509.NameAttribute(NameOID.COMMON_NAME, "Federated IDS Root CA"),
    ])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True,
                crl_sign=True, encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )
    _save_pem_cert(ca_cert, out / "ca.crt")
    _save_pem_key(ca_key, out / "ca.key")

    # ---------- Server leaf cert signed by CA
    srv_key = _rsa_key()
    srv_name = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Federated IDS"),
        x509.NameAttribute(NameOID.COMMON_NAME, "flower-server"),
    ])
    san = x509.SubjectAlternativeName([
        x509.DNSName("flower-server"),
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_cert.subject)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(san, critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    _save_pem_cert(srv_cert, out / "server.crt")
    _save_pem_key(srv_key, out / "server.key")

    print(f"[certs] wrote {out / 'ca.crt'}")
    print(f"[certs] wrote {out / 'ca.key'}")
    print(f"[certs] wrote {out / 'server.crt'}")
    print(f"[certs] wrote {out / 'server.key'}")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "backend/certs"
    generate(out)
