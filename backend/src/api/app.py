"""Flask + Flask-SocketIO application factory.

Run locally:
    PYTHONPATH=backend python -m src.api.app --config backend/configs/default.yaml

The server binds host:port from `api:` in the YAML config, enables CORS
for the Vite dev server and docker-compose frontend, and starts a
background thread tailing `backend/logs/rounds.jsonl` written by the
Flower server.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from flask import Flask
from flask_cors import CORS
from flask_socketio import SocketIO

from .db import EventDB
from .events import EventBus
from .mailer import Mailer, MailerConfig
from .round_tail import RoundTail
from .routes import build_blueprint

log = logging.getLogger(__name__)


def create_app(cfg: dict) -> tuple[Flask, SocketIO, EventBus, Optional[RoundTail]]:
    """Build the Flask + Socket.IO stack. Returned objects are wired together
    and ready for `socketio.run(app, ...)` or Flask test-client use.
    """
    app = Flask(__name__)
    app.config.update(cfg=cfg)

    # --- CORS for the React dev server + Docker frontend
    cors_origins = cfg.get("api", {}).get(
        "cors_origins", ["http://localhost:3000", "http://localhost:5173"]
    )
    CORS(app, resources={r"/api/*": {"origins": cors_origins}})

    # --- SQLite
    sqlite_path = cfg["api"]["sqlite_path"]
    db = EventDB(sqlite_path)
    app.config["db"] = db

    # --- Socket.IO (threading mode: simplest + works on Windows without eventlet)
    sio = SocketIO(
        app,
        cors_allowed_origins=cors_origins,
        async_mode="threading",
        logger=False,
        engineio_logger=False,
    )
    app.config["sio"] = sio

    # --- Mailer
    mailer_cfg = MailerConfig.from_dict(cfg.get("api", {}).get("smtp", {}))
    mailer = Mailer(mailer_cfg)
    app.config["mailer"] = mailer

    # --- EventBus wires everything together
    bus = EventBus(db=db, socketio=sio, mailer=mailer)
    app.config["bus"] = bus

    # --- REST routes
    app.register_blueprint(build_blueprint())

    # --- Socket.IO connect hook (no-op, but lets the client verify session)
    @sio.on("connect")
    def _on_connect():
        sio.emit("server:hello", {"ok": True})

    # --- Round tail (skipped for unit tests; returned to the caller).
    tail: Optional[RoundTail] = None
    log_path = cfg.get("federated", {}).get("log_path", "backend/logs/rounds.jsonl")
    if log_path:
        tail = RoundTail(log_path, on_record=_dispatch_round_record(bus))
    return app, sio, bus, tail


def _dispatch_round_record(bus: EventBus):
    """Translate a Flower RoundLogger JSONL record into an EventBus call."""
    def _on(record: Dict[str, Any]):
        round_number = int(record.get("round", 0))
        phase = str(record.get("phase", "fit"))
        agg = record.get("aggregated_metrics") or {}
        clients: List[Dict[str, Any]] = record.get("clients") or []

        bus.emit_round(
            round_number=round_number,
            phase=phase,
            aggregated_loss=_as_float(agg.get("loss")) or _as_float(record.get("aggregated_loss")),
            aggregated_epsilon=_as_float(agg.get("epsilon")),
            clients=clients,
        )
        # Mark every participating client as "training" during fit, "online" after.
        status = "training" if phase == "fit" else "online"
        for c in clients:
            cid = str(c.get("client", c.get("client_id", "?")))
            bus.emit_client_status(client_id=cid, status=status)
    return _on


def _as_float(x) -> Optional[float]:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


# ---------------- CLI ---------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="IDS dashboard Flask + Socket.IO API.")
    p.add_argument("--config", default="backend/configs/default.yaml")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    app, sio, _, tail = create_app(cfg)
    if tail is not None:
        tail.start()

    host = cfg["api"]["host"]
    port = int(cfg["api"]["port"])
    log.info("Starting Flask API on %s:%d", host, port)
    sio.run(app, host=host, port=port, debug=False,
            allow_unsafe_werkzeug=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
