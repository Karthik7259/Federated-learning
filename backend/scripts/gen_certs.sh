#!/usr/bin/env bash
# OpenSSL alternative to gen_certs.py. Produces identical cert roles:
#   backend/certs/ca.crt, ca.key, server.crt, server.key
#
# Usage:  bash backend/scripts/gen_certs.sh
set -euo pipefail

OUT="${1:-backend/certs}"
mkdir -p "$OUT"
cd "$OUT"

# --- CA
openssl genrsa -out ca.key 2048
openssl req -x509 -new -key ca.key -sha256 -days 365 -out ca.crt \
  -subj "/C=US/O=Federated IDS/CN=Federated IDS Root CA"

# --- Server key + CSR
openssl genrsa -out server.key 2048
openssl req -new -key server.key -out server.csr \
  -subj "/C=US/O=Federated IDS/CN=flower-server"

# --- SAN config for the leaf
cat > server.ext <<EOF
authorityKeyIdentifier=keyid,issuer
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=@alt
[alt]
DNS.1=flower-server
DNS.2=localhost
IP.1=127.0.0.1
EOF

openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days 365 -sha256 -extfile server.ext

rm -f server.csr server.ext ca.srl
echo "[certs] wrote $OUT/{ca.crt,ca.key,server.crt,server.key}"
