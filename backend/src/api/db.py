"""SQLite persistence for the IDS dashboard API.

Four tables:

- rounds        one row per federated round; aggregated metrics + per-client JSON blob.
- clients       current known clients (id, status, last_seen).
- alerts        attack detections pushed by clients.
- metrics       per-round per-client scalars (loss, epsilon, mse).

All writes use `INSERT OR REPLACE` where that makes sense so restarts are
idempotent. We open the DB with `check_same_thread=False` so the Flask
worker threads + background round-tail thread can share one connection.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    round_number       INTEGER PRIMARY KEY,
    phase              TEXT,
    timestamp          REAL,
    aggregated_loss    REAL,
    aggregated_epsilon REAL,
    num_clients        INTEGER,
    clients_json       TEXT
);

CREATE TABLE IF NOT EXISTS clients (
    client_id   TEXT PRIMARY KEY,
    status      TEXT,
    last_seen   REAL,
    metadata    TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   REAL NOT NULL,
    client_id   TEXT NOT NULL,
    attack_type TEXT NOT NULL,
    confidence  REAL,
    severity    TEXT,
    source_seq  TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_time ON alerts (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_client ON alerts (client_id);
CREATE INDEX IF NOT EXISTS idx_alerts_type ON alerts (attack_type);

CREATE TABLE IF NOT EXISTS metrics (
    round_number INTEGER,
    client_id    TEXT,
    loss         REAL,
    epsilon      REAL,
    mse          REAL,
    timestamp    REAL,
    PRIMARY KEY (round_number, client_id)
);
CREATE INDEX IF NOT EXISTS idx_metrics_round ON metrics (round_number);
"""


class EventDB:
    """Thin, thread-safe sqlite3 helper used by the Flask app + round tail."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + a single re-entrant lock gives us a
        # single connection shared across workers without dropping writes.
        self._conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------------- rounds -----------------------------------------
    def upsert_round(
        self,
        round_number: int,
        phase: str,
        aggregated_loss: Optional[float],
        aggregated_epsilon: Optional[float],
        clients: List[Dict[str, Any]],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO rounds
                   (round_number, phase, timestamp, aggregated_loss,
                    aggregated_epsilon, num_clients, clients_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    round_number, phase, time.time(),
                    aggregated_loss, aggregated_epsilon,
                    len(clients), json.dumps(clients),
                ),
            )

    def list_rounds(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM rounds ORDER BY round_number DESC LIMIT ?", (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if d.get("clients_json"):
                d["clients"] = json.loads(d.pop("clients_json"))
            else:
                d["clients"] = []
                d.pop("clients_json", None)
            out.append(d)
        return list(reversed(out))

    def latest_round(self) -> Optional[Dict[str, Any]]:
        rounds = self.list_rounds(limit=1)
        return rounds[-1] if rounds else None

    # ---------------- clients ----------------------------------------
    def upsert_client(self, client_id: str, status: str,
                      metadata: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO clients (client_id, status, last_seen, metadata)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(client_id) DO UPDATE SET
                     status=excluded.status,
                     last_seen=excluded.last_seen,
                     metadata=COALESCE(excluded.metadata, metadata)""",
                (client_id, status, time.time(),
                 json.dumps(metadata) if metadata else None),
            )

    def list_clients(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM clients ORDER BY client_id ASC"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if d.get("metadata"):
                try:
                    d["metadata"] = json.loads(d["metadata"])
                except Exception:
                    pass
            out.append(d)
        return out

    # ---------------- alerts -----------------------------------------
    def insert_alert(
        self,
        *,
        client_id: str,
        attack_type: str,
        confidence: float,
        severity: str,
        source_seq: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        ts = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO alerts
                     (timestamp, client_id, attack_type, confidence, severity, source_seq)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (ts, client_id, attack_type, float(confidence), severity, source_seq),
            )
            return int(cur.lastrowid)

    def list_alerts(
        self,
        *,
        limit: int = 200,
        client_id: Optional[str] = None,
        attack_type: Optional[str] = None,
        min_severity: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        q = "SELECT * FROM alerts WHERE 1=1"
        params: list = []
        if client_id:
            q += " AND client_id = ?"; params.append(client_id)
        if attack_type:
            q += " AND attack_type = ?"; params.append(attack_type)
        if min_severity:
            rank = SEVERITY_RANK.get(min_severity.lower(), 0)
            keep = [s for s, r in SEVERITY_RANK.items() if r >= rank]
            placeholders = ",".join(["?"] * len(keep))
            q += f" AND lower(severity) IN ({placeholders})"; params.extend(keep)
        q += " ORDER BY timestamp DESC LIMIT ?"; params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    # ---------------- metrics ----------------------------------------
    def upsert_metric(
        self,
        *,
        round_number: int,
        client_id: str,
        loss: Optional[float] = None,
        epsilon: Optional[float] = None,
        mse: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO metrics
                     (round_number, client_id, loss, epsilon, mse, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (round_number, client_id, loss, epsilon, mse, time.time()),
            )

    def list_metrics(self, *, client_id: Optional[str] = None,
                     round_number: Optional[int] = None) -> List[Dict[str, Any]]:
        q = "SELECT * FROM metrics WHERE 1=1"
        params: list = []
        if client_id:
            q += " AND client_id = ?"; params.append(client_id)
        if round_number is not None:
            q += " AND round_number = ?"; params.append(round_number)
        q += " ORDER BY round_number ASC, client_id ASC"
        with self._lock:
            rows = self._conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]


# -------- severity ranking ----------------------------------------------------

SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

# Mapping of attack category -> default severity. The client may override.
ATTACK_SEVERITY = {
    "DDoS":        "critical",
    "DoS":         "high",
    "Heartbleed":  "critical",
    "Infiltration":"critical",
    "BruteForce":  "high",
    "Botnet":      "high",
    "PortScan":    "medium",
    "WebAttack":   "medium",
}


def default_severity(attack_type: str) -> str:
    return ATTACK_SEVERITY.get(attack_type, "medium")
