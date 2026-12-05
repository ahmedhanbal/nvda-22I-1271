"""Chronological walk-forward training, calibration benchmarking, and MLflow logging."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from src.config import FROZEN_POLICY
from src.data.features import (
    FEATURE_COLUMNS,
    build_supervised_dataset,
    causal_baseline_probabilities,
)
from src.data.validator import canonical_bars_sha256, load_csv_bars, validate_bars
from src.ml.gate import GateDecision, evaluate_quality_gate
from src.ml.model import CANDIDATE_SPECS, CalibratedNVDAClassifier, ModelSpec
from src.ml.registry import (
    load_active_model,
    next_version_name,
    promote_model_version,
    save_model_artifact,
    write_model_manifest,
)

logger = logging.getLogger(__name__)

DRIFT_REFERENCE_FEATURES = ("ret_1d", "vol_log_z20", "hl_range")


@dataclass
class TrainingOutcome:
    model_version: str
    model_sha256: str
    model_family: str
    trained_through: str
    data_sha256: str
    dvc_revision: str
    mlflow_run_id: str | None
    validation_metrics: dict[str, Any]
    candidate_benchmarks: dict[str, dict[str, float]]
    gate_decision: GateDecision
    promoted: bool
    previous_version: str | None


def compute_reference_stats(X: pd.DataFrame, ref_brier: float = 0.25) -> dict[str, Any]:
    """Capture training distribution summary for leak-free PSI & regime drift checks."""
    n_bins = FROZEN_POLICY.drift_psi_bins
    alpha = FROZEN_POLICY.drift_psi_laplace_alpha
    psi_bins: dict[str, dict[str, list[float]]] = {}
    for col in DRIFT_REFERENCE_FEATURES:
        vals = X[col].astype(float).to_numpy()
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 3:
            edges = np.array([-1e12, float(np.median(vals)), 1e12], dtype=float)
        else:
            edges[0] = -1e12
            edges[-1] = 1e12
        counts, _ = np.histogram(np.clip(vals, edges[0], edges[-1]), bins=edges)
        props = (counts + alpha) / float(np.sum(counts) + alpha * len(counts))
        psi_bins[col] = {
            "edges": [float(e) for e in edges],
            "expected_props": [float(p) for p in props],
        }

    ret_vals = X["ret_1d"].astype(float).to_numpy()
    vol20_vals = X["vol_20d"].astype(float).to_numpy()
    return {
        "psi_bins": psi_bins,
        "ref_mean_ret_1d": float(np.mean(ret_vals)),
        "ref_std_ret_1d": float(np.std(ret_vals) + 1e-8),
        "ref_median_vol_20d": float(np.median(vol20_vals) + 1e-8),
        "ref_mean_vol_20d": float(np.mean(vol20_vals) + 1e-8),
        "ref_brier_score": float(ref_brier),
        "n_train_rows": int(len(X)),
    }


def walk_forward_evaluate(
    df: pd.DataFrame,
    spec: ModelSpec,
    n_splits: int = 5,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Expanding-window chronological walk-forward evaluation (zero future leakage)."""
    ds = build_supervised_dataset(df)
    X, y = ds.X, ds.y
    n = len(X)
    if n < FROZEN_POLICY.min_labeled_rows_for_retrain:
        raise ValueError(
            f"Need at least {FROZEN_POLICY.min_labeled_rows_for_retrain} labeled rows, got {n}"
        )

    min_train = max(60, int(n * 0.45))
    val_total = n - min_train
    fold_size = max(12, val_total // n_splits)

    # Map supervised row i back to its original df row index for causal baseline lookup
    date_to_idx = {str(d): i for i, d in enumerate(df["date"].astype(str).values)}
    df_indices = np.array([date_to_idx[str(d)] for d in ds.feature_dates], dtype=int)

    oof_probs: list[float] = []
    oof_y: list[int] = []
    oof_df_idx: list[int] = []

    cursor = min_train
    while cursor < n:
        end = min(n, cursor + fold_size)
        if end <= cursor:
            break
        X_train, y_train = X.iloc[:cursor], y[:cursor]
        X_val, y_val = X.iloc[cursor:end], y[cursor:end]

        clf = CalibratedNVDAClassifier(spec=spec)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba_up(X_val)

        oof_probs.extend(probs.tolist())
        oof_y.extend(y_val.tolist())
        oof_df_idx.extend(df_indices[cursor:end].tolist())
        cursor = end

    probs_arr = np.asarray(oof_probs, dtype=float)
    y_arr = np.asarray(oof_y, dtype=int)
    idx_arr = np.asarray(oof_df_idx, dtype=int)

    base_probs = causal_baseline_probabilities(
        df,
        idx_arr,
        window=FROZEN_POLICY.baseline_window,
        clip_min=FROZEN_POLICY.baseline_clip_min,
        clip_max=FROZEN_POLICY.baseline_clip_max,
    )

    model_brier = float(brier_score_loss(y_arr, probs_arr))
    baseline_brier = float(brier_score_loss(y_arr, base_probs))
    if baseline_brier <= 0.0:
        brier_skill = 1.0 if model_brier <= 0.0 else 0.0
    else:
        brier_skill = float(np.clip(1.0 - (model_brier / baseline_brier), 0.0, 1.0))

    preds = (probs_arr > 0.5).astype(int)
    raw_acc = float(accuracy_score(y_arr, preds))
    if len(np.unique(y_arr)) == 2:
        bal_acc = float(balanced_accuracy_score(y_arr, preds))
        ll = float(log_loss(y_arr, probs_arr, labels=[0, 1]))
    else:
        bal_acc = raw_acc
        ll = float(log_loss(y_arr, probs_arr, labels=[0, 1]))

    metrics = {
        "brier_score": round(model_brier, 6),
        "baseline_brier_score": round(baseline_brier, 6),
        "brier_skill": round(brier_skill, 6),
        "raw_accuracy": round(raw_acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "log_loss": round(ll, 6),
        "coverage": 1.0,
        "n_val_samples": int(len(y_arr)),
        "prob_mean": round(float(np.mean(probs_arr)), 6),
        "prob_std": round(float(np.std(probs_arr)), 6),
    }
    return metrics, probs_arr, y_arr


def _read_dvc_revision(repo_root: Path | None = None) -> str:
    candidates = []
    if repo_root is not None:
        candidates.append(repo_root)
    candidates.extend([Path.cwd(), Path(__file__).resolve().parents[2], Path("/app")])
    for root in candidates:
        dvc_file = root / "data" / "nvda.csv.dvc"
        if dvc_file.exists():
            for line in dvc_file.read_text(encoding="utf-8").splitlines():
                line_s = line.strip()
                if line_s.startswith("md5:"):
                    return line_s.split(":", 1)[1].strip()
    return "runtime-snapshot"


def _log_to_mlflow(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    artifact_paths: list[Path],
) -> str | None:
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.set_tags({k: str(v)[:250] for k, v in tags.items()})
            for ap in artifact_paths:
                if ap.exists():
                    mlflow.log_artifact(str(ap))
            return str(run.info.run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("MLflow remote tracking failed (%s); falling back to local SQLite store", exc)
        try:
            import tempfile
            import mlflow

            db_path = Path(tempfile.gettempdir()) / "nvda_mlflow_fallback.db"
            fallback_uri = f"sqlite:///{db_path.as_posix()}"
            mlflow.set_tracking_uri(fallback_uri)
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
                mlflow.log_metrics(
                    {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
                )
                mlflow.set_tags({k: str(v)[:250] for k, v in tags.items()})
                for ap in artifact_paths:
                    if ap.exists():
                        mlflow.log_artifact(str(ap))
                return str(run.info.run_id)
        except Exception as exc2:  # noqa: BLE001
            logger.error("MLflow fallback logging also failed: %s", exc2)
            return None


def train_and_evaluate_bars(
    bars: list[dict[str, Any]],
    models_dir: Path,
    mlflow_tracking_uri: str,
    trigger_reason: str = "manual_train",
    auto_promote: bool = True,
    manifest_path: Path | None = None,
    force_spec: ModelSpec | None = None,
    dvc_revision: str | None = None,
    experiment_name: str = "nvda-market-intelligence",
) -> TrainingOutcome:
    """Validate bars, benchmark candidate families, log MLflow run, apply gate, and optionally promote."""
    vr = validate_bars(bars)
    if not vr.valid or vr.dataframe is None:
        raise ValueError(f"Training data failed OHLCV validation: {vr.errors[:5]}")

    df = vr.dataframe
    data_sha = vr.data_sha256 or canonical_bars_sha256(bars) or "unknown"
    ds = build_supervised_dataset(df)

    specs_to_try = (force_spec,) if force_spec is not None else CANDIDATE_SPECS
    benchmarks: dict[str, dict[str, float]] = {}
    best_spec: ModelSpec | None = None
    best_metrics: dict[str, float] | None = None
    best_oof_probs: np.ndarray | None = None

    for spec in specs_to_try:
        m, probs, _ = walk_forward_evaluate(df, spec=spec)
        benchmarks[spec.name] = m
        if best_metrics is None or m["brier_score"] < best_metrics["brier_score"]:
            best_spec = spec
            best_metrics = m
            best_oof_probs = probs

    assert best_spec is not None and best_metrics is not None and best_oof_probs is not None

    # Fit winning candidate on full supervised history (latest label date = trained_through <= as_of)
    final_model = CalibratedNVDAClassifier(spec=best_spec)
    final_model.fit(ds.X, ds.y)
    ref_stats = compute_reference_stats(ds.X, ref_brier=best_metrics["brier_score"])

    incumbent = load_active_model(models_dir)
    incumbent_metrics = incumbent.metadata.get("validation_metrics") if incumbent else None
    previous_version = incumbent.model_version if incumbent else None

    gate_decision = evaluate_quality_gate(
        candidate_metrics=best_metrics,
        candidate_oof_probs=best_oof_probs,
        incumbent_metrics=incumbent_metrics,
        trigger_reason=trigger_reason,
    )

    version = next_version_name(models_dir)
    dvc_rev = dvc_revision or _read_dvc_revision()

    metadata: dict[str, Any] = {
        "model_version": version,
        "model_family": best_spec.name,
        "blend_lr_weight": best_spec.blend_lr_weight,
        "shrinkage": best_spec.shrinkage,
        "feature_columns": list(FEATURE_COLUMNS),
        "trained_through": ds.trained_through,
        "n_supervised_rows": int(len(ds.X)),
        "data_sha256": data_sha,
        "dvc_revision": dvc_rev,
        "trigger_reason": trigger_reason,
        "validation_metrics": best_metrics,
        "candidate_benchmarks": benchmarks,
        "gate_decision": gate_decision.to_dict(),
        "reference_stats": ref_stats,
        "mlflow_experiment": experiment_name,
    }

    model_path, model_sha = save_model_artifact(models_dir, version, final_model, metadata)

    mlflow_run_id = _log_to_mlflow(
        tracking_uri=mlflow_tracking_uri,
        experiment_name=experiment_name,
        run_name=f"{version}-{trigger_reason}",
        params={
            "model_version": version,
            "model_family": best_spec.name,
            "blend_lr_weight": best_spec.blend_lr_weight,
            "shrinkage": best_spec.shrinkage,
            "n_features": len(FEATURE_COLUMNS),
            "n_supervised_rows": len(ds.X),
            "trained_through": ds.trained_through,
            "trigger_reason": trigger_reason,
            "data_sha256": data_sha,
            "dvc_revision": dvc_rev,
        },
        metrics=best_metrics,
        tags={
            "model_version": version,
            "model_sha256": model_sha,
            "gate_passed": str(gate_decision.passed).lower(),
            "promoted": str(bool(auto_promote and gate_decision.passed)).lower(),
            "previous_version": str(previous_version or "none"),
        },
        artifact_paths=[model_path, models_dir / version / "metadata.json"],
    )

    # Update saved metadata with mlflow_run_id
    metadata["mlflow_run_id"] = mlflow_run_id
    metadata["model_sha256"] = model_sha
    metadata["model_path"] = str(model_path)
    meta_path = models_dir / version / "metadata.json"
    import json

    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    promoted = False
    if auto_promote and gate_decision.passed:
        promote_model_version(
            models_dir=models_dir,
            new_version=version,
            reason=f"quality_gate_passed:{trigger_reason}",
            manifest_path=manifest_path,
        )
        promoted = True
    elif manifest_path is not None and incumbent is not None:
        write_model_manifest(models_dir, manifest_path)

    return TrainingOutcome(
        model_version=version,
        model_sha256=model_sha,
        model_family=best_spec.name,
        trained_through=ds.trained_through,
        data_sha256=data_sha,
        dvc_revision=dvc_rev,
        mlflow_run_id=mlflow_run_id,
        validation_metrics=best_metrics,
        candidate_benchmarks=benchmarks,
        gate_decision=gate_decision,
        promoted=promoted,
        previous_version=previous_version,
    )


def train_from_csv(
    csv_path: Path,
    models_dir: Path,
    mlflow_tracking_uri: str,
    trigger_reason: str = "offline_train",
    auto_promote: bool = True,
    manifest_path: Path | None = None,
) -> TrainingOutcome:
    bars = load_csv_bars(csv_path)
    return train_and_evaluate_bars(
        bars=bars,
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_tracking_uri,
        trigger_reason=trigger_reason,
        auto_promote=auto_promote,
        manifest_path=manifest_path,
    )
