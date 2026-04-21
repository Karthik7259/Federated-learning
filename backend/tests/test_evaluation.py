"""Tests for the evaluation metrics + report generator + /api/evaluation route."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.labels import BENIGN
from src.evaluation.metrics import compute_per_attack_metrics, flatten_for_table
from src.evaluation.report import generate_report


# ------------- metrics --------------------------------------------------------

def test_metrics_perfect_predictions():
    y_true = np.array([BENIGN, BENIGN, "DDoS", "DDoS", "PortScan"])
    y_pred = y_true.copy()
    m = compute_per_attack_metrics(y_true, y_pred)
    assert m["accuracy"] == 1.0
    assert m["benign_fpr"] == 0.0
    assert m["per_attack"]["DDoS"]["f1"] == 1.0
    assert m["per_attack"]["PortScan"]["f1"] == 1.0
    assert m["macro_f1"] == 1.0


def test_metrics_all_wrong_predictions():
    y_true = np.array([BENIGN, "DDoS", "PortScan"])
    # Predict everything as benign -> recall 0 on each attack class.
    y_pred = np.array([BENIGN, BENIGN, BENIGN])
    m = compute_per_attack_metrics(y_true, y_pred)
    assert m["per_attack"]["DDoS"]["recall"] == 0.0
    assert m["per_attack"]["PortScan"]["recall"] == 0.0
    assert m["benign_fpr"] == 0.0  # no benign misclassified
    assert m["accuracy"] == pytest.approx(1/3)


def test_metrics_benign_fpr_counts_misclassified_benign():
    y_true = np.array([BENIGN, BENIGN, BENIGN, BENIGN])
    # Half of benign flagged as attack.
    y_pred = np.array([BENIGN, BENIGN, "DDoS", "DDoS"])
    m = compute_per_attack_metrics(y_true, y_pred)
    assert m["benign_fpr"] == 0.5


def test_flatten_for_table_shape():
    metrics = {
        "federated": {
            "per_attack": {
                "DDoS":     {"f1": 0.9, "precision": 0.9, "recall": 0.9, "fpr": 0.01},
                "PortScan": {"f1": 0.7, "precision": 0.7, "recall": 0.7, "fpr": 0.05},
            },
        },
        "centralized": {
            "per_attack": {
                "DDoS": {"f1": 0.95, "precision": 0.95, "recall": 0.95, "fpr": 0.005},
            },
        },
    }
    rows = flatten_for_table(metrics)
    assert len(rows) == 2
    rows_by_attack = {r["attack"]: r for r in rows}
    assert rows_by_attack["DDoS"]["federated"]["f1"] == 0.9
    assert rows_by_attack["DDoS"]["centralized"]["f1"] == 0.95
    # PortScan has no centralized entry -> key absent.
    assert "centralized" not in rows_by_attack["PortScan"]


# ------------- report generator ----------------------------------------------

def _toy_result(mode: str, acc: float) -> dict:
    return {
        "mode": mode,
        "epsilon_spent": 1.2 if mode == "federated" else None,
        "accuracy": acc,
        "macro_f1": acc - 0.05,
        "benign_fpr": 0.02,
        "num_samples": 1000,
        "num_benign": 500,
        "num_attack": 500,
        "per_attack": {
            "DDoS":     {"f1": acc, "precision": acc, "recall": acc, "fpr": 0.01},
            "PortScan": {"f1": acc - 0.1, "precision": acc, "recall": acc - 0.1, "fpr": 0.02},
        },
    }


def test_generate_report_writes_html_json_and_charts(tmp_path):
    metrics_by_mode = {
        "federated":   _toy_result("federated",   0.92),
        "centralized": _toy_result("centralized", 0.95),
        "local_only":  _toy_result("local_only",  0.80),
    }
    sweep = [
        {"epsilon": 0.1, "accuracy": 0.75, "macro_f1": 0.65, "benign_fpr": 0.05, "epsilon_spent": 0.1},
        {"epsilon": 1.0, "accuracy": 0.90, "macro_f1": 0.85, "benign_fpr": 0.03, "epsilon_spent": 1.0},
        {"epsilon": 10.0,"accuracy": 0.93, "macro_f1": 0.89, "benign_fpr": 0.02, "epsilon_spent": 10.0},
    ]
    html_path = generate_report(metrics_by_mode, sweep, tmp_path, meta={"quick": True})
    assert html_path.exists() and html_path.suffix == ".html"
    # JSON manifest
    manifest = json.loads((tmp_path / "report.json").read_text())
    assert {"per_attack", "privacy_sweep", "modes", "generated_at"} <= manifest.keys()
    # Chart files
    assert (tmp_path / "charts" / "f1_bars.png").exists()
    assert (tmp_path / "charts" / "heatmap.png").exists()
    assert (tmp_path / "charts" / "privacy.png").exists()
    # HTML mentions our modes
    html = html_path.read_text()
    assert "federated" in html and "centralized" in html and "local_only" in html


def test_generate_report_skips_privacy_chart_if_no_sweep(tmp_path):
    metrics_by_mode = {"federated": _toy_result("federated", 0.9)}
    generate_report(metrics_by_mode, [], tmp_path)
    assert not (tmp_path / "charts" / "privacy.png").exists()


# ------------- /api/evaluation endpoint --------------------------------------

def test_api_evaluation_returns_empty_when_no_manifest(tmp_path):
    from src.api.app import create_app
    cfg = {
        "federated": {"rounds": 10, "log_path": str(tmp_path / "rounds.jsonl")},
        "api": {"host": "127.0.0.1", "port": 5050,
                "sqlite_path": str(tmp_path / "events.db"),
                "cors_origins": [], "smtp": {"enabled": False}},
        "evaluation": {"report_dir": str(tmp_path / "nonexistent-reports")},
    }
    app, *_ = create_app(cfg)
    client = app.test_client()
    r = client.get("/api/evaluation")
    assert r.status_code == 200
    data = r.get_json()
    assert data["per_attack"] == [] and data["privacy_sweep"] == []


def test_api_evaluation_serves_manifest(tmp_path):
    from src.api.app import create_app
    manifest = {
        "generated_at": "now", "meta": {},
        "per_attack": [{"attack": "DDoS"}], "privacy_sweep": [{"epsilon": 1.0}],
        "modes": {},
    }
    (tmp_path / "report.json").write_text(json.dumps(manifest))
    cfg = {
        "federated": {"rounds": 10, "log_path": str(tmp_path / "rounds.jsonl")},
        "api": {"host": "127.0.0.1", "port": 5050,
                "sqlite_path": str(tmp_path / "events.db"),
                "cors_origins": [], "smtp": {"enabled": False}},
        "evaluation": {"report_dir": str(tmp_path)},
    }
    app, *_ = create_app(cfg)
    client = app.test_client()
    r = client.get("/api/evaluation")
    assert r.status_code == 200
    assert r.get_json()["per_attack"] == [{"attack": "DDoS"}]
