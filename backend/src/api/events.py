"""Event emitter: persist to SQLite + broadcast over Socket.IO.

Every write path in the API goes through this class so that REST handlers,
the background round tail, and unit tests all produce identical events.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from .db import EventDB, default_severity
from .mailer import Mailer

log = logging.getLogger(__name__)


class EventBus:
    """Thin facade over (db, socketio, mailer).

    Unit tests can construct this with a stub socketio (e.g., a Mock) and
    still exercise the persistence path.
    """

    def __init__(self, db: EventDB, socketio, mailer: Optional[Mailer] = None):
        self.db = db
        self.sio = socketio
        self.mailer = mailer

    # ---------------- alerts -----------------------------------------
    def emit_alert(
        self,
        *,
        client_id: str,
        attack_type: str,
        confidence: float,
        severity: Optional[str] = None,
        source_seq: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        sev = (severity or default_severity(attack_type)).lower()
        ts = float(timestamp if timestamp is not None else time.time())
        alert_id = self.db.insert_alert(
            client_id=client_id, attack_type=attack_type,
            confidence=float(confidence), severity=sev,
            source_seq=source_seq, timestamp=ts,
        )
        payload = {
            "id": alert_id,
            "timestamp": ts,
            "client_id": client_id,
            "attack_type": attack_type,
            "confidence": float(confidence),
            "severity": sev,
            "source_seq": source_seq,
        }
        if self.sio is not None:
            self.sio.emit("alert:new", payload)
        if self.mailer is not None:
            # Fire-and-forget; never raise from here.
            try:
                self.mailer.send_alert(payload)
            except Exception as exc:  # noqa: BLE001
                log.warning("Mailer raised: %s", exc)
        return payload

    # ---------------- training rounds --------------------------------
    def emit_round(
        self,
        *,
        round_number: int,
        phase: str,
        aggregated_loss: Optional[float],
        aggregated_epsilon: Optional[float],
        clients: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        self.db.upsert_round(
            round_number=round_number,
            phase=phase,
            aggregated_loss=aggregated_loss,
            aggregated_epsilon=aggregated_epsilon,
            clients=clients,
        )
        # Mirror per-client scalars into the metrics table so the Evaluation
        # page can plot loss/epsilon over rounds.
        for c in clients:
            m = c.get("metrics") or {}
            self.db.upsert_metric(
                round_number=round_number,
                client_id=str(c.get("client", c.get("client_id", "?"))),
                loss=_float_or_none(m.get("loss")),
                epsilon=_float_or_none(m.get("epsilon")),
                mse=_float_or_none(m.get("mse")),
            )
        payload = {
            "round": round_number,
            "phase": phase,
            "aggregated_loss": aggregated_loss,
            "aggregated_epsilon": aggregated_epsilon,
            "clients": clients,
            "timestamp": time.time(),
        }
        if self.sio is not None:
            self.sio.emit("training:round", payload)
        return payload

    # ---------------- client status ----------------------------------
    def emit_client_status(
        self, *, client_id: str, status: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.db.upsert_client(client_id=client_id, status=status, metadata=metadata)
        payload = {
            "client_id": client_id,
            "status": status,
            "metadata": metadata or {},
            "timestamp": time.time(),
        }
        if self.sio is not None:
            self.sio.emit("client:status", payload)
        return payload


def _float_or_none(x) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None
