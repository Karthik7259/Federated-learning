"""Flask Blueprint with the REST endpoints used by the React dashboard.

Endpoints:
  GET  /api/health                  quick liveness probe
  GET  /api/clients                 all known clients + status
  POST /api/clients/<id>/status     manually set client status (dev aid)
  GET  /api/metrics                 per-round, per-client metrics
  GET  /api/metrics/rounds          aggregated per-round metrics
  GET  /api/alerts                  recent alerts (filterable)
  POST /api/alerts                  submit a new alert (used by clients)
  GET  /api/training/status         summary: current round, total rounds,
                                    active clients, aggregated loss/epsilon
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

from flask import Blueprint, current_app, jsonify, request


def build_blueprint() -> Blueprint:
    bp = Blueprint("api", __name__, url_prefix="/api")

    # --------------------------- infra ---------------------------
    @bp.get("/health")
    def health():
        return jsonify({"status": "ok", "timestamp": time.time()})

    # --------------------------- clients -------------------------
    @bp.get("/clients")
    def list_clients():
        db = current_app.config["db"]
        return jsonify({"clients": db.list_clients()})

    @bp.post("/clients/<client_id>/status")
    def set_client_status(client_id: str):
        data: Dict[str, Any] = request.get_json(silent=True) or {}
        status = data.get("status", "online")
        metadata = data.get("metadata") or {}
        bus = current_app.config["bus"]
        payload = bus.emit_client_status(
            client_id=client_id, status=status, metadata=metadata,
        )
        return jsonify(payload), 200

    # --------------------------- metrics -------------------------
    @bp.get("/metrics")
    def list_metrics():
        db = current_app.config["db"]
        client_id = request.args.get("client_id")
        rnd = request.args.get("round", type=int)
        return jsonify({"metrics": db.list_metrics(
            client_id=client_id, round_number=rnd,
        )})

    @bp.get("/metrics/rounds")
    def list_rounds():
        db = current_app.config["db"]
        limit = request.args.get("limit", default=100, type=int)
        return jsonify({"rounds": db.list_rounds(limit=limit)})

    # --------------------------- alerts --------------------------
    @bp.get("/alerts")
    def list_alerts():
        db = current_app.config["db"]
        limit = request.args.get("limit", default=200, type=int)
        client_id = request.args.get("client_id")
        attack_type = request.args.get("attack_type")
        min_severity = request.args.get("min_severity")
        return jsonify({"alerts": db.list_alerts(
            limit=limit, client_id=client_id,
            attack_type=attack_type, min_severity=min_severity,
        )})

    @bp.post("/alerts")
    def post_alert():
        data: Dict[str, Any] = request.get_json(silent=True) or {}
        required = ("client_id", "attack_type", "confidence")
        missing = [k for k in required if k not in data]
        if missing:
            return jsonify({"error": f"missing fields: {missing}"}), 400
        bus = current_app.config["bus"]
        payload = bus.emit_alert(
            client_id=data["client_id"],
            attack_type=data["attack_type"],
            confidence=float(data["confidence"]),
            severity=data.get("severity"),
            source_seq=data.get("source_seq"),
            timestamp=data.get("timestamp"),
        )
        return jsonify(payload), 201

    # --------------------------- evaluation ----------------------
    @bp.get("/evaluation")
    def evaluation():
        """Serve the Stage 9 evaluation manifest (report.json) if present."""
        cfg = current_app.config["cfg"]
        report_dir = Path(cfg.get("evaluation", {}).get(
            "report_dir", "backend/src/evaluation/reports"
        ))
        manifest = report_dir / "report.json"
        if not manifest.exists():
            return jsonify({"per_attack": [], "privacy_sweep": [],
                            "generated_at": None, "meta": {}}), 200
        try:
            return jsonify(json.loads(manifest.read_text())), 200
        except Exception as exc:   # noqa: BLE001
            return jsonify({"error": f"failed to read report: {exc}"}), 500

    # --------------------------- training ------------------------
    @bp.get("/training/status")
    def training_status():
        db = current_app.config["db"]
        cfg = current_app.config["cfg"]
        latest = db.latest_round() or {}
        clients = db.list_clients()
        active = [c for c in clients if c.get("status") in ("online", "training")]
        return jsonify({
            "current_round": int(latest.get("round_number", 0)),
            "total_rounds": int(cfg["federated"]["rounds"]),
            "phase": latest.get("phase"),
            "aggregated_loss": latest.get("aggregated_loss"),
            "aggregated_epsilon": latest.get("aggregated_epsilon"),
            "num_active_clients": len(active),
            "num_clients": len(clients),
            "timestamp": latest.get("timestamp"),
        })

    return bp
