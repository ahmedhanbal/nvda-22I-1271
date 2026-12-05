"""Command-line entrypoints for training, model inspection, and replay simulation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.agent.state import DurableStateStore
from src.config import Settings
from src.data.validator import load_csv_bars
from src.ml.registry import load_active_model, rollback_active_model
from src.ml.train import train_and_evaluate_bars, train_from_csv


def cmd_train(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    models_dir = Path(args.models_dir) if args.models_dir else cfg.models_dir
    evidence_dir = Path(args.evidence_path) if args.evidence_path else cfg.evidence_path
    manifest_path = Path(args.manifest_path) if args.manifest_path else (evidence_dir / "model_manifest.json")
    mlflow_uri = args.mlflow_uri or cfg.mlflow_tracking_uri

    # In replay mode, prefer currently visible clean history if persisted in state.db
    bars = None
    if cfg.data_mode == "replay" and not args.dataset:
        state = DurableStateStore(evidence_dir)
        saved_bars = state.get_kv("clean_history_bars", None)
        if saved_bars:
            bars = saved_bars

    if bars is not None:
        outcome = train_and_evaluate_bars(
            bars=bars,
            models_dir=models_dir,
            mlflow_tracking_uri=mlflow_uri,
            trigger_reason=args.reason,
            auto_promote=not args.no_promote,
            manifest_path=manifest_path,
        )
    else:
        csv_path = Path(args.dataset) if args.dataset else cfg.dataset_path
        outcome = train_from_csv(
            csv_path=csv_path,
            models_dir=models_dir,
            mlflow_tracking_uri=mlflow_uri,
            trigger_reason=args.reason,
            auto_promote=not args.no_promote,
            manifest_path=manifest_path,
        )

    summary = {
        "model_version": outcome.model_version,
        "model_sha256": outcome.model_sha256,
        "model_family": outcome.model_family,
        "trained_through": outcome.trained_through,
        "data_sha256": outcome.data_sha256,
        "dvc_revision": outcome.dvc_revision,
        "mlflow_run_id": outcome.mlflow_run_id,
        "validation_metrics": outcome.validation_metrics,
        "candidate_benchmarks": outcome.candidate_benchmarks,
        "gate_passed": outcome.gate_decision.passed,
        "gate_reasons": outcome.gate_decision.reasons,
        "promoted": outcome.promoted,
        "previous_version": outcome.previous_version,
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    models_dir = Path(args.models_dir) if args.models_dir else cfg.models_dir
    evidence_dir = Path(args.evidence_path) if args.evidence_path else cfg.evidence_path
    ptr = rollback_active_model(
        models_dir=models_dir,
        reason=args.reason,
        manifest_path=evidence_dir / "model_manifest.json",
    )
    print(json.dumps(ptr, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    loaded = load_active_model(cfg.models_dir)
    if loaded is None:
        print(json.dumps({"active_model": None}))
        return 1
    print(
        json.dumps(
            {
                "model_version": loaded.model_version,
                "model_sha256": loaded.model_sha256,
                "trained_through": loaded.trained_through,
                "validation_metrics": loaded.metadata.get("validation_metrics"),
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NVDA Market Intelligence CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train, evaluate, log to MLflow, and apply promotion gate")
    p_train.add_argument("--dataset", default=None, help="Path to OHLCV CSV")
    p_train.add_argument("--models-dir", default=None, help="Directory for versioned model artifacts")
    p_train.add_argument("--evidence-path", default=None, help="Directory for evidence/manifest")
    p_train.add_argument("--manifest-path", default=None, help="Explicit output path for model_manifest.json")
    p_train.add_argument("--mlflow-uri", default=None, help="MLflow tracking URI")
    p_train.add_argument("--reason", default="cli_train", help="Trigger reason label")
    p_train.add_argument("--no-promote", action="store_true", help="Do not promote even if gate passes")
    p_train.set_defaults(func=cmd_train)

    p_rb = sub.add_parser("rollback", help="Roll back active model to previous version")
    p_rb.add_argument("--models-dir", default=None)
    p_rb.add_argument("--evidence-path", default=None)
    p_rb.add_argument("--reason", default="cli_rollback")
    p_rb.set_defaults(func=cmd_rollback)

    p_st = sub.add_parser("status", help="Inspect active deployed model")
    p_st.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
