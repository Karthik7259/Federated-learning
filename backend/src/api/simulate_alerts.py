"""Optional helper: spray synthetic alerts at the Flask API so the
dashboard has motion while the FL run is still warming up.

Usage:
    PYTHONPATH=backend python -m src.api.simulate_alerts \\
        --url http://localhost:5000 --count 20 --interval 1.5
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from typing import List

import requests

from .db import ATTACK_SEVERITY


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:5000")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--clients", nargs="+", default=["client_0", "client_1", "client_2"])
    args = p.parse_args(argv)

    attacks: List[str] = list(ATTACK_SEVERITY.keys())
    for i in range(args.count):
        body = {
            "client_id": random.choice(args.clients),
            "attack_type": random.choice(attacks),
            "confidence": round(random.uniform(0.6, 0.99), 3),
        }
        r = requests.post(f"{args.url}/api/alerts", json=body, timeout=5)
        r.raise_for_status()
        print(f"[{i+1:>3}] sent {body['attack_type']:<13} "
              f"conf={body['confidence']:.2f} client={body['client_id']}")
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
