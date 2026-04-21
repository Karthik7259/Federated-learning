"""Tests for the Flask + Socket.IO API.

- REST routes: status codes, payloads, filtering.
- Socket.IO events fire on alert + round + client-status writes.
- Round-log file tailer translates Flower JSONL into EventBus calls.
- SQLite schema round-trips data correctly.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import pytest

from src.api.app import create_app
from src.api.db import EventDB, default_severity
from src.api.events import EventBus
from src.api.round_tail import RoundTail


@pytest.fixture
def cfg(tmp_path):
    return {
        "federated": {"rounds": 10, "log_path": str(tmp_path / "rounds.jsonl")},
        "api": {
            "host": "127.0.0.1",
            "port": 5050,
            "sqlite_path": str(tmp_path / "events.db"),
            "cors_origins": ["http://localhost:5173"],
            "smtp": {"enabled": False},
        },
    }


@pytest.fixture
def wired(cfg):
    app, sio, bus, tail = create_app(cfg)
    app.config["TESTING"] = True
    yield app, sio, bus, tail
    # teardown
    app.config["db"].close()


# ------------- db -------------------------------------------------------------

def test_db_roundtrip_alerts(tmp_path):
    db = EventDB(tmp_path / "x.db")
    a_id = db.insert_alert(
        client_id="c1", attack_type="DDoS", confidence=0.95,
        severity="critical",
    )
    assert a_id > 0
    rows = db.list_alerts()
    assert len(rows) == 1 and rows[0]["attack_type"] == "DDoS"

    # filtering by attack type
    db.insert_alert(client_id="c2", attack_type="PortScan",
                    confidence=0.7, severity="medium")
    assert len(db.list_alerts(attack_type="DDoS")) == 1
    assert len(db.list_alerts(client_id="c2")) == 1

    # severity filter keeps only those >= threshold
    hi = db.list_alerts(min_severity="high")
    assert all(r["severity"] in ("high", "critical") for r in hi)


def test_db_metrics_roundtrip(tmp_path):
    db = EventDB(tmp_path / "x.db")
    db.upsert_metric(round_number=1, client_id="c1", loss=0.5, epsilon=0.3)
    db.upsert_metric(round_number=1, client_id="c1", loss=0.4, epsilon=0.6)  # overwrite
    rows = db.list_metrics(client_id="c1")
    assert len(rows) == 1 and rows[0]["loss"] == 0.4


def test_db_rounds_and_latest(tmp_path):
    db = EventDB(tmp_path / "x.db")
    db.upsert_round(round_number=1, phase="fit", aggregated_loss=0.5,
                    aggregated_epsilon=0.3, clients=[{"client": "c1"}])
    db.upsert_round(round_number=2, phase="fit", aggregated_loss=0.3,
                    aggregated_epsilon=0.6, clients=[{"client": "c1"}])
    latest = db.latest_round()
    assert latest["round_number"] == 2


# ------------- REST -----------------------------------------------------------

def test_health_endpoint(wired):
    app, *_ = wired
    client = app.test_client()
    r = client.get("/api/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_post_and_list_alerts(wired):
    app, *_ = wired
    client = app.test_client()
    body = {"client_id": "c1", "attack_type": "DDoS", "confidence": 0.92}
    r = client.post("/api/alerts", json=body)
    assert r.status_code == 201
    data = r.get_json()
    assert data["attack_type"] == "DDoS"
    assert data["severity"] == "critical"       # default_severity(DDoS)
    # list
    r = client.get("/api/alerts")
    assert r.status_code == 200
    alerts = r.get_json()["alerts"]
    assert len(alerts) == 1


def test_post_alert_rejects_missing_fields(wired):
    app, *_ = wired
    client = app.test_client()
    r = client.post("/api/alerts", json={"client_id": "c1"})
    assert r.status_code == 400
    assert "missing fields" in r.get_json()["error"]


def test_clients_and_status_endpoints(wired):
    app, *_ = wired
    client = app.test_client()
    r = client.post("/api/clients/c1/status",
                    json={"status": "training", "metadata": {"ip": "10.0.0.1"}})
    assert r.status_code == 200
    r = client.get("/api/clients")
    clients = r.get_json()["clients"]
    assert any(c["client_id"] == "c1" and c["status"] == "training" for c in clients)


def test_training_status_endpoint(wired):
    app, sio, bus, _ = wired
    # Emit a fake round.
    bus.emit_round(
        round_number=3, phase="fit",
        aggregated_loss=0.1, aggregated_epsilon=0.9,
        clients=[{"client": "c1", "metrics": {"loss": 0.1, "epsilon": 0.9}}],
    )
    bus.emit_client_status(client_id="c1", status="online")
    client = app.test_client()
    r = client.get("/api/training/status")
    assert r.status_code == 200
    data = r.get_json()
    assert data["current_round"] == 3
    assert data["total_rounds"] == 10
    assert data["num_active_clients"] == 1


# ------------- Socket.IO broadcasts ------------------------------------------

def test_socketio_alert_new_emits(wired):
    """Verify the 'alert:new' event fires when /api/alerts receives a POST."""
    app, sio, bus, _ = wired
    test_client = sio.test_client(app)
    assert test_client.is_connected()
    test_client.get_received()   # drain server:hello from connect

    http_client = app.test_client()
    http_client.post("/api/alerts", json={
        "client_id": "c1", "attack_type": "PortScan", "confidence": 0.8,
    })
    msgs = test_client.get_received()
    names = [m["name"] for m in msgs]
    assert "alert:new" in names
    payload = next(m for m in msgs if m["name"] == "alert:new")["args"][0]
    assert payload["attack_type"] == "PortScan"
    assert payload["severity"] == default_severity("PortScan")


def test_socketio_training_round_emits(wired):
    app, sio, bus, _ = wired
    tc = sio.test_client(app)
    tc.get_received()
    bus.emit_round(
        round_number=1, phase="fit",
        aggregated_loss=0.3, aggregated_epsilon=0.5,
        clients=[{"client": "c1", "metrics": {"loss": 0.3, "epsilon": 0.5}}],
    )
    msgs = tc.get_received()
    names = [m["name"] for m in msgs]
    assert "training:round" in names


def test_socketio_client_status_emits(wired):
    app, sio, bus, _ = wired
    tc = sio.test_client(app)
    tc.get_received()
    bus.emit_client_status(client_id="c2", status="offline")
    names = [m["name"] for m in tc.get_received()]
    assert "client:status" in names


# ------------- RoundTail ------------------------------------------------------

def test_round_tail_reads_appended_jsonl(tmp_path):
    seen = []
    log_path = tmp_path / "rounds.jsonl"
    log_path.write_text("")
    tail = RoundTail(log_path, on_record=seen.append, poll_interval=0.05)
    tail.start()
    try:
        records = [
            {"phase": "fit", "round": 1, "clients": []},
            {"phase": "evaluate", "round": 1, "clients": []},
            {"phase": "fit", "round": 2, "clients": []},
        ]
        with open(log_path, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
                f.flush()
        # Poll with deadline for robustness.
        deadline = time.time() + 3.0
        while len(seen) < 3 and time.time() < deadline:
            time.sleep(0.05)
        assert len(seen) == 3
        assert [r["round"] for r in seen] == [1, 1, 2]
    finally:
        tail.stop()


def test_round_tail_skips_malformed_lines(tmp_path):
    seen = []
    log_path = tmp_path / "rounds.jsonl"
    log_path.write_text("not-json\n" + json.dumps({"round": 5}) + "\n")
    tail = RoundTail(log_path, on_record=seen.append, poll_interval=0.05)
    tail.start()
    try:
        deadline = time.time() + 2.0
        while len(seen) < 1 and time.time() < deadline:
            time.sleep(0.05)
        assert len(seen) == 1 and seen[0]["round"] == 5
    finally:
        tail.stop()
