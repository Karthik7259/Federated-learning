"""HTML + JSON report generator using Jinja2 + Matplotlib.

Writes:
  <report_dir>/report.html           human-readable
  <report_dir>/report.json           machine-readable (served by /api/evaluation)
  <report_dir>/charts/*.png          embedded in the HTML

The JSON schema matches what the React Evaluation page expects:
  {
    "per_attack":    [ {attack, federated:{f1,p,r,fpr}, centralized:{...}, local_only:{...}} ],
    "privacy_sweep": [ {epsilon, accuracy, f1} ],
    "generated_at":  iso-datetime,
    "meta":          { config summary }
  }
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from jinja2 import Environment, BaseLoader

from .metrics import flatten_for_table

log = logging.getLogger(__name__)

sns.set_theme(style="darkgrid")


# ---------------- charts ------------------------------------------------------

def _chart_f1_bars(
    metrics_by_mode: Dict[str, Dict[str, Any]], out_path: Path,
) -> None:
    """Grouped bar chart: per-attack F1 across modes."""
    attacks = sorted({a for m in metrics_by_mode.values()
                      for a in m.get("per_attack", {}).keys()})
    modes = list(metrics_by_mode.keys())
    x = np.arange(len(attacks))
    width = 0.8 / max(len(modes), 1)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, mode in enumerate(modes):
        vals = [
            metrics_by_mode[mode].get("per_attack", {}).get(a, {}).get("f1", 0.0)
            for a in attacks
        ]
        ax.bar(x + i * width, vals, width, label=mode)
    ax.set_xticks(x + width * (len(modes) - 1) / 2)
    ax.set_xticklabels(attacks, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Per-attack F1: federated vs centralized vs local-only")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _chart_privacy_utility(
    sweep: List[Dict[str, Any]], out_path: Path,
) -> None:
    if not sweep:
        return
    eps = [p["epsilon"] for p in sweep]
    acc = [p["accuracy"] for p in sweep]
    f1 = [p.get("macro_f1", 0.0) for p in sweep]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(eps, acc, marker="o", label="accuracy")
    ax.plot(eps, f1,  marker="s", label="macro F1")
    ax.set_xscale("log")
    ax.set_xlabel("Target ε (log)")
    ax.set_ylabel("metric")
    ax.set_ylim(0, 1)
    ax.set_title("Privacy-utility trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _chart_per_mode_matrix(
    metrics_by_mode: Dict[str, Dict[str, Any]], out_path: Path,
) -> None:
    """Heatmap: rows = attack category, cols = mode, cells = F1."""
    attacks = sorted({a for m in metrics_by_mode.values()
                      for a in m.get("per_attack", {}).keys()})
    modes = list(metrics_by_mode.keys())
    if not attacks or not modes:
        return
    mat = np.zeros((len(attacks), len(modes)))
    for i, a in enumerate(attacks):
        for j, mode in enumerate(modes):
            mat[i, j] = metrics_by_mode[mode].get("per_attack", {}).get(a, {}).get("f1", 0.0)

    fig, ax = plt.subplots(figsize=(1.6 * len(modes) + 2, 0.45 * len(attacks) + 2))
    sns.heatmap(
        mat, annot=True, fmt=".2f",
        xticklabels=modes, yticklabels=attacks, vmin=0, vmax=1,
        cmap="viridis", ax=ax, cbar_kws={"label": "F1"},
    )
    ax.set_title("F1 heatmap")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------- HTML --------------------------------------------------------

_HTML_TMPL = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Federated IDS — Evaluation Report</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif;
           background: #0f172a; color: #e2e8f0; margin: 0; padding: 2rem; }
    h1, h2 { color: #f8fafc; }
    .meta { color: #94a3b8; font-size: 0.9rem; margin-bottom: 2rem; }
    table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
    th, td { padding: 0.5rem 0.75rem; border-bottom: 1px solid #334155; text-align: right; }
    th:first-child, td:first-child { text-align: left; font-weight: 600; }
    thead th { background: #1e293b; color: #cbd5e1; }
    .mode-group { border-left: 2px solid #334155; }
    img { max-width: 100%; border-radius: 6px; margin: 1rem 0; background: #111827; padding: 0.5rem; }
    .chip { display: inline-block; padding: 2px 8px; border-radius: 999px;
            background: #1e293b; color: #93c5fd; font-size: 0.75rem; margin-right: 4px; }
    .pass { color: #34d399; } .fail { color: #f87171; }
    section { margin-bottom: 3rem; }
  </style>
</head>
<body>
  <h1>Federated IDS — Evaluation Report</h1>
  <div class="meta">
    Generated at {{ generated_at }} ·
    {% for k, v in meta.items() %}<span class="chip">{{ k }}: {{ v }}</span>{% endfor %}
  </div>

  <section>
    <h2>Summary</h2>
    <table>
      <thead><tr>
        <th>Mode</th><th>Accuracy</th><th>Macro F1</th><th>Benign FPR</th>
        <th>ε spent</th><th>Samples</th>
      </tr></thead>
      <tbody>
        {% for mode, m in modes.items() %}
        <tr>
          <td>{{ mode }}</td>
          <td>{{ "%.3f"|format(m.accuracy) }}</td>
          <td>{{ "%.3f"|format(m.macro_f1) }}</td>
          <td>{{ "%.3f"|format(m.benign_fpr) }}</td>
          <td>{{ ("%.3f"|format(m.epsilon_spent)) if m.epsilon_spent else "—" }}</td>
          <td>{{ m.num_samples }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>

  {% if charts.f1_bars %}
  <section>
    <h2>Per-attack F1</h2>
    <img src="{{ charts.f1_bars }}" alt="F1 bars" />
  </section>
  {% endif %}

  {% if charts.heatmap %}
  <section>
    <h2>F1 Heatmap</h2>
    <img src="{{ charts.heatmap }}" alt="F1 heatmap" />
  </section>
  {% endif %}

  <section>
    <h2>Per-attack breakdown</h2>
    <table>
      <thead>
        <tr>
          <th rowspan="2">Attack</th>
          {% for mode in modes.keys() %}
          <th colspan="4" class="mode-group">{{ mode }}</th>
          {% endfor %}
        </tr>
        <tr>
          {% for _mode in modes.keys() %}
          <th class="mode-group">F1</th><th>P</th><th>R</th><th>FPR</th>
          {% endfor %}
        </tr>
      </thead>
      <tbody>
        {% for row in per_attack %}
        <tr>
          <td>{{ row.attack }}</td>
          {% for mode in modes.keys() %}
            {% set m = row.get(mode) %}
            <td class="mode-group">{{ ("%.3f"|format(m.f1)) if m else "—" }}</td>
            <td>{{ ("%.3f"|format(m.precision)) if m else "—" }}</td>
            <td>{{ ("%.3f"|format(m.recall))    if m else "—" }}</td>
            <td>{{ ("%.3f"|format(m.fpr))       if m else "—" }}</td>
          {% endfor %}
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>

  {% if charts.privacy %}
  <section>
    <h2>Privacy-utility trade-off</h2>
    <img src="{{ charts.privacy }}" alt="privacy utility" />
    <table>
      <thead><tr>
        <th>Target ε</th><th>Accuracy</th><th>Macro F1</th><th>Benign FPR</th>
      </tr></thead>
      <tbody>
        {% for p in privacy_sweep %}
        <tr>
          <td>{{ p.epsilon }}</td>
          <td>{{ "%.3f"|format(p.accuracy) }}</td>
          <td>{{ "%.3f"|format(p.macro_f1) }}</td>
          <td>{{ "%.3f"|format(p.benign_fpr) }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>
  {% endif %}
</body>
</html>
"""


def generate_report(
    metrics_by_mode: Dict[str, Dict[str, Any]],
    privacy_sweep: List[Dict[str, Any]],
    out_dir: str | Path,
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write the HTML + JSON report. Returns path to the HTML."""
    out = Path(out_dir)
    charts_dir = out / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    chart_paths: Dict[str, str] = {}
    _chart_f1_bars(metrics_by_mode, charts_dir / "f1_bars.png")
    chart_paths["f1_bars"] = "charts/f1_bars.png"
    _chart_per_mode_matrix(metrics_by_mode, charts_dir / "heatmap.png")
    chart_paths["heatmap"] = "charts/heatmap.png"
    if privacy_sweep:
        _chart_privacy_utility(privacy_sweep, charts_dir / "privacy.png")
        chart_paths["privacy"] = "charts/privacy.png"

    per_attack_rows = flatten_for_table(metrics_by_mode)
    generated_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    env = Environment(loader=BaseLoader(), autoescape=True, trim_blocks=True, lstrip_blocks=True)
    tmpl = env.from_string(_HTML_TMPL)
    html = tmpl.render(
        generated_at=generated_at,
        meta=meta or {},
        modes=metrics_by_mode,
        per_attack=per_attack_rows,
        privacy_sweep=privacy_sweep,
        charts=chart_paths,
    )
    html_path = out / "report.html"
    html_path.write_text(html, encoding="utf-8")

    # Machine-readable manifest for the React Evaluation page.
    manifest = {
        "generated_at": generated_at,
        "meta": meta or {},
        "modes": metrics_by_mode,
        "per_attack": per_attack_rows,
        "privacy_sweep": [
            {
                "epsilon": p["epsilon"],
                "accuracy": p["accuracy"],
                "f1": p.get("macro_f1"),
                "benign_fpr": p.get("benign_fpr"),
            } for p in privacy_sweep
        ],
    }
    (out / "report.json").write_text(json.dumps(manifest, indent=2))
    log.info("Wrote report: %s + report.json + charts", html_path)
    return html_path
