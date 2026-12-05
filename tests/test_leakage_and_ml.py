"""Tests for strict chronological causality, zero label leakage, and walk-forward ML quality."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.features import build_supervised_dataset, compute_causal_features
from src.data.validator import load_csv_bars, validate_bars
from src.ml.registry import sha256_file
from src.ml.train import train_and_evaluate_bars


def test_features_have_zero_future_leakage() -> None:
    bars = load_csv_bars(Path("data/nvda.csv"))[:250]
    df = validate_bars(bars).dataframe
    assert df is not None

    feats_orig = compute_causal_features(df)

    # Drastically perturb all rows strictly after index 150
    df_perturbed = df.copy()
    df_perturbed.loc[151:, ["open", "high", "low", "close"]] *= 5.0
    df_perturbed.loc[151:, "volume"] *= 10

    feats_pert = compute_causal_features(df_perturbed)

    # Every feature for rows 0..150 MUST be identical (zero lookahead)
    pd.testing.assert_frame_equal(feats_orig.iloc[:151], feats_pert.iloc[:151])


def test_labels_exclude_final_row_and_ties_are_down() -> None:
    # Build 30 rows where row 28 -> row 29 is an exact close tie
    dates = pd.bdate_range("2024-01-02", periods=30).strftime("%Y-%m-%d").tolist()
    closes = [100.0 + i * 0.5 for i in range(30)]
    closes[29] = closes[28]  # exact tie on final labeled transition
    rows = [
        {
            "date": d,
            "open": c,
            "high": c + 1.0,
            "low": c - 1.0,
            "close": c,
            "volume": 1000000 + i * 1000,
        }
        for i, (d, c) in enumerate(zip(dates, closes))
    ]
    df = validate_bars(rows).dataframe
    assert df is not None

    ds = build_supervised_dataset(df)
    # Final visible bar (dates[-1]) must NOT be a feature date
    assert dates[-1] not in ds.feature_dates
    # Latest label date equals final visible bar date (<= as_of)
    assert ds.trained_through == dates[-1]
    # Tie transition (close[29] == close[28]) must be encoded as 0 (DOWN)
    assert int(ds.y[-1]) == 0


def test_walk_forward_training_produces_calibrated_model_and_manifest(tmp_path: Path) -> None:
    bars = load_csv_bars(Path("data/nvda.csv"))[:450]
    models_dir = tmp_path / "models"
    manifest_path = tmp_path / "model_manifest.json"
    mlflow_db = tmp_path / "mlflow.db"

    outcome = train_and_evaluate_bars(
        bars=bars,
        models_dir=models_dir,
        mlflow_tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
        trigger_reason="pytest_train",
        auto_promote=True,
        manifest_path=manifest_path,
    )

    assert outcome.promoted is True
    assert outcome.gate_decision.passed is True
    assert outcome.trained_through == bars[-1]["date"]
    assert 0.0 < outcome.validation_metrics["brier_score"] <= 0.255
    assert outcome.validation_metrics["coverage"] == 1.0
    assert outcome.mlflow_run_id is not None

    model_file = models_dir / outcome.model_version / "model.joblib"
    assert model_file.exists()
    assert sha256_file(model_file) == outcome.model_sha256
    assert manifest_path.exists()
