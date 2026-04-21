"""Top-level evaluation CLI.

Runs centralized, local-only, and federated training in-process, then an
optional ε sweep, and writes the HTML + JSON report.

Usage:
    PYTHONPATH=backend python -m src.evaluation.run_evaluation \\
        --config backend/configs/default.yaml \\
        [--quick] [--skip-sweep]

`--quick` uses small caps so a full end-to-end pass finishes in a few
minutes on a laptop. Remove it for the real evaluation run.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from ..privacy.engine import DPConfig
from .report import generate_report
from .runner import RunnerConfig, run_centralized, run_epsilon_sweep, run_federated, run_local_only


def _runner_from_args(cfg: Dict[str, Any], args) -> RunnerConfig:
    eval_cfg = cfg.get("evaluation", {}) or {}
    rc = RunnerConfig(
        cfg=cfg,
        partitions_dir=cfg["data"]["partitions_dir"],
        max_benign_per_client=args.max_benign,
        max_eval_per_client=args.max_eval,
        epochs=args.epochs,
        federated_rounds=args.federated_rounds,
        batch_size=int(cfg["training"]["batch_size"]),
        device="cpu",
        epsilon_sweep=tuple(eval_cfg.get("epsilon_sweep", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0])),
        skip_dp=args.skip_dp,
        seed=int(cfg.get("seed", 42)),
    )
    return rc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 9 evaluation runner.")
    p.add_argument("--config", default="backend/configs/default.yaml")
    p.add_argument("--out-dir", default=None,
                   help="Override evaluation.report_dir from the config.")
    p.add_argument("--quick", action="store_true",
                   help="Small caps + 2 FL rounds. Used for smoke testing.")
    p.add_argument("--skip-sweep", action="store_true",
                   help="Skip the epsilon sweep (faster).")
    p.add_argument("--skip-dp", action="store_true",
                   help="Run centralized/local/federated without Opacus.")
    p.add_argument("--max-benign", type=int, default=20_000)
    p.add_argument("--max-eval",   type=int, default=30_000)
    p.add_argument("--epochs",     type=int, default=3)
    p.add_argument("--federated-rounds", type=int, default=3)
    args = p.parse_args(argv)

    if args.quick:
        args.max_benign = min(args.max_benign, 8_000)
        args.max_eval   = min(args.max_eval, 15_000)
        args.epochs = min(args.epochs, 2)
        args.federated_rounds = min(args.federated_rounds, 2)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    rc = _runner_from_args(cfg, args)
    report_dir = Path(args.out_dir or cfg["evaluation"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)

    # Build the DP config for the non-sweep runs (ε = target from YAML).
    dp_for_baseline = None if args.skip_dp else DPConfig.from_dict(cfg["privacy"])

    metrics_by_mode: Dict[str, Dict[str, Any]] = {}
    metrics_by_mode["federated"]   = run_federated(rc, dp_cfg=dp_for_baseline)
    metrics_by_mode["centralized"] = run_centralized(rc, dp_cfg=dp_for_baseline)
    metrics_by_mode["local_only"]  = run_local_only(rc, dp_cfg=dp_for_baseline)

    privacy_sweep: List[Dict[str, Any]] = []
    if not args.skip_sweep:
        privacy_sweep = run_epsilon_sweep(rc)

    html_path = generate_report(
        metrics_by_mode=metrics_by_mode,
        privacy_sweep=privacy_sweep,
        out_dir=report_dir,
        meta={
            "config": str(Path(args.config).as_posix()),
            "quick": args.quick,
            "skip_dp": args.skip_dp,
            "max_benign": rc.max_benign_per_client,
            "max_eval": rc.max_eval_per_client,
            "epochs": rc.epochs,
            "federated_rounds": rc.federated_rounds,
        },
    )
    print(f"\n[report] {html_path}")
    print(f"[report] manifest: {html_path.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
