"""CICIDS-2017 label normalization.

The raw Label column in CIC's CSVs uses fine-grained attack names
(`DoS Hulk`, `Web Attack – XSS`, `FTP-Patator`, ...). We collapse them
into the 6 coarse categories used throughout the project, plus BENIGN.
"""
from __future__ import annotations

from typing import Dict

# Coarse-grained attack categories emitted to the dashboard / classifier head.
BENIGN = "BENIGN"
ATTACK_CATEGORIES = (
    "DDoS",
    "BruteForce",
    "PortScan",
    "Botnet",
    "WebAttack",
    "Infiltration",
    "DoS",        # kept distinct from DDoS (CICIDS has both)
    "Heartbleed",
)

# Map of raw Label values (after strip + title-case normalization) -> category.
_RAW_TO_CATEGORY: Dict[str, str] = {
    "benign": BENIGN,
    # DDoS
    "ddos": "DDoS",
    # DoS family
    "dos hulk": "DoS",
    "dos goldeneye": "DoS",
    "dos slowloris": "DoS",
    "dos slowhttptest": "DoS",
    # Brute force
    "ftp-patator": "BruteForce",
    "ssh-patator": "BruteForce",
    # Port scan
    "portscan": "PortScan",
    # Botnet
    "bot": "Botnet",
    # Web attacks (CIC uses an en-dash or hyphen inconsistently)
    # _canon() has already replaced any unicode dash with ASCII '-'.
    "web attack - brute force": "WebAttack",
    "web attack - xss": "WebAttack",
    "web attack - sql injection": "WebAttack",
    # Infiltration
    "infiltration": "Infiltration",
    # Heartbleed
    "heartbleed": "Heartbleed",
}


def _canon(s: str) -> str:
    """Canonicalize: lowercase, strip, collapse any unicode dash-like or
    control char into an ASCII '-', then collapse runs of whitespace."""
    import re
    s = str(s).strip().lower()
    # CIC's 'Web Attack' labels use a Windows-1252 byte (0x96) that reads
    # as U+0096 under latin-1 and U+2013/2014 under utf-8. Normalize them all.
    # Normalize all dash-likes AND the Unicode replacement char (U+FFFD)
    # that CIC's 'Web Attack' labels contain instead of an en-dash.
    s = re.sub(r"[\u0096\u2013\u2014\u2212\ufffd]", "-", s)
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_label(raw: str) -> str:
    """Normalize a raw CIC label string into one of the coarse categories.

    Unknown labels are returned as-is (stripped) so callers can spot them.
    """
    if raw is None:
        return BENIGN
    key = _canon(raw)
    return _RAW_TO_CATEGORY.get(key, str(raw).strip() or BENIGN)
