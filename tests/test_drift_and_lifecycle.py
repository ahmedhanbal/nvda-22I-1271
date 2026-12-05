"""Tests for drift detection, insufficient-data blocking/resume, promotion, rejection, and rollback."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from src.agent.orchestrator import OperationalAgent
from src.agent.state import DurableStateStore
from src.config import Settings
from src.data.validator import load_csv_bars, validate_bars
from src.drift.detector import evaluate_drift
from src.ml.gate import evaluate_quality_gate
from src.ml.registry import load_active_model, rollback_active_model
from src.ml.train import train_and_evaluate_bars


def test_drift_detector_flags_volatility_regime_shift_and_matured_bias(tmp_path: Path) -> None:
    bars = load_csv_bars(Path("data/nvda.csv"))[:420]
    models_dir = tmp_path / "models"
    train_and_evaluate_bars(
        bars=bars[:340],
        models_dir=models_dir,
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        auto_promote=True,
    )
    loaded = load_active_model(models_dir)
    assert loaded is not None

    # 1. Clean in-distribution window MUST be evaluated and NOT false-alarm
    clean_df = validate_bars(bars[:340]).dataframe
    assert clean_df is not None
    rep_clean = evaluate_drift(clean_df, loaded.reference_stats)
    assert rep_clean.evaluated is True
    assert rep_clean.drift_detected is False
    assert rep_clean.vol_ratio < 2.5

    # 2. Insufficient window MUST explicitly report evaluated=False (never silent no-drift)
    short_df = validate_bars(bars[:30]).dataframe
    assert short_df is not None
    rep_short = evaluate_drift(short_df, loaded.reference_stats)
    assert rep_short.evaluated is False
    assert rep_short.status_reason == "insufficient_window"

    # 3. Malformed PSI reference bin lengths MUST NOT silently return 0.0
    bad_ref = copy.deepcopy(loaded.reference_stats)
    bad_ref["psi_bins"]["ret_1d"]["expected_props"] = [0.5, 0.5]  # mismatches 5 bins
    rep_bad_ref = evaluate_drift(clean_df, bad_ref)
    assert rep_bad_ref.evaluated is False
    assert rep_bad_ref.status_reason == "invalid_reference_stats"

    # 4. Synthetic volatility shock on last 25 valid bars MUST trigger drift with consistent details
    shocked = copy.deepcopy(bars[:365])
    prev_c = float(shocked[-26]["close"])
    for i in range(len(shocked) - 25, len(shocked)):
        sign = 1.0 if i % 2 == 0 else -1.0
        new_c = round(prev_c * (1.0 + 0.14 * sign), 4)
        new_o = round(prev_c * (1.0 + 0.03 * sign), 4)
        shocked[i]["open"] = new_o
        shocked[i]["close"] = new_c
        shocked[i]["high"] = round(max(new_o, new_c) * 1.04, 4)
        shocked[i]["low"] = round(max(0.01, min(new_o, new_c) * 0.96), 4)
        shocked[i]["volume"] = int(shocked[i]["volume"] * 5)
        prev_c = new_c

    shocked_df = validate_bars(shocked).dataframe
    assert shocked_df is not None
    rep_shock = evaluate_drift(shocked_df, loaded.reference_stats)
    assert rep_shock.evaluated is True
    assert rep_shock.drift_detected is True
    assert rep_shock.drift_type == "DATA_DRIFT"
    details = rep_shock.to_details()
    assert details["drift_type"] == "DATA_DRIFT"
    assert details["triggered_by"] is not None
    assert details["statistic"] >= details["threshold"]
    assert "DATA_DRIFT" in rep_shock.format_concise_summary()

    # 5. Matured prediction bias (20 consistently wrong predictions >= 2 SE) MUST trigger drift
    bad_matured = [(0.85, 0) for _ in range(20)]
    rep_bias = evaluate_drift(clean_df, loaded.reference_stats, matured_outcomes=bad_matured)
    assert rep_bias.drift_detected is True
    assert rep_bias.drift_type == "CONCEPT_BIAS_DRIFT"
    assert rep_bias.matured_brier is not None and rep_bias.matured_brier > 0.275
    bias_details = rep_bias.to_details()
    assert bias_details["drift_type"] == "CONCEPT_BIAS_DRIFT"
    assert bias_details["triggered_by"] in {"matured_brier_degradation", "calibration_bias_shift"}
    assert bias_details["statistic"] >= bias_details["threshold"]


def test_quality_gate_demonstrates_both_promotion_and_rejection_plus_rollback(tmp_path: Path) -> None:
    bars = load_csv_bars(Path("data/nvda.csv"))[:500]
    models_dir = tmp_path / "models"
    manifest = tmp_path / "manifest.json"
    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    # 1. Initial training -> nvda-v1 promoted
    out1 = train_and_evaluate_bars(
        bars=bars[:350],
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        trigger_reason="initial_v1",
        auto_promote=True,
        manifest_path=manifest,
    )
    assert out1.promoted is True
    assert out1.model_version == "nvda-v1"

    # 2. Subsequent training on expanded clean window -> nvda-v2 promoted
    out2 = train_and_evaluate_bars(
        bars=bars[:500],
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        trigger_reason="drift_retrain_v2",
        auto_promote=True,
        manifest_path=manifest,
    )
    assert out2.promoted is True
    assert out2.model_version == "nvda-v2"
    active = load_active_model(models_dir)
    assert active is not None and active.model_version == "nvda-v2"

    # 3. Candidate rejection check: degraded Brier & degenerate probs MUST fail gate
    bad_decision = evaluate_quality_gate(
        candidate_metrics={"brier_score": 0.31, "n_val_samples": 100},
        candidate_oof_probs=np.full(100, 0.5),
        incumbent_metrics=out2.validation_metrics,
        trigger_reason="drift_retrain_bad_candidate",
    )
    assert bad_decision.passed is False
    assert len(bad_decision.reasons) >= 2
    # Incumbent remains untouched
    active_after_reject = load_active_model(models_dir)
    assert active_after_reject is not None and active_after_reject.model_version == "nvda-v2"

    # 4. Explicit rollback restores nvda-v1 atomically
    ptr = rollback_active_model(models_dir, reason="pytest_rollback_check", manifest_path=manifest)
    assert ptr["active_version"] == "nvda-v1"
    reloaded = load_active_model(models_dir)
    assert reloaded is not None and reloaded.model_version == "nvda-v1"


def test_retrain_blocks_on_insufficient_data_and_resumes_when_sufficient(tmp_path: Path) -> None:
    bars = load_csv_bars(Path("data/nvda.csv"))[:300]
    models_dir = tmp_path / "models"
    ev_dir = tmp_path / "evidence"
    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    train_and_evaluate_bars(
        bars=bars[:200],
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        auto_promote=True,
    )

    cfg = Settings(
        roll_no="22I-1271",
        data_mode="offline",
        dataset_path=tmp_path / "nonexistent.csv",
        market_api_url="",
        market_api_token="",
        session_id="test-sess",
        poll_seconds=1.0,
        bars_limit=750,
        evidence_path=ev_dir,
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        slack_webhook_url="",
    )
    state = DurableStateStore(ev_dir)
    agent = OperationalAgent(cfg, state, client=None)

    # Trigger with only 60 bars (< 120 labeled rows required) -> MUST block and set pending trigger
    agent._trigger_retrain_async(
        event_id="evt-0001",
        trigger_evidence_id="evt-0001-drift-01",
        bars=bars[:60],
        data_sha256="sha-short",
        drift_reasons=["synthetic_test_drift"],
    )
    assert state.get_kv("pending_retrain_trigger") == "evt-0001-drift-01"

    # Now resume with 260 valid bars (>= 120 labeled rows) -> MUST initiate & promote nvda-v2
    agent._trigger_retrain_async(
        event_id="evt-0002",
        trigger_evidence_id="evt-0001-drift-01",
        bars=bars[:260],
        data_sha256="sha-full",
        drift_reasons=["resumed_after_insufficient_data"],
    )
    assert agent._retrain_thread is not None
    agent._retrain_thread.join(timeout=30.0)
    assert state.get_kv("pending_retrain_trigger") is None

    events = [
        json.loads(line)
        for line in (ev_dir / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    actions_outcomes = [(e["action"], e["outcome"]) for e in events]
    assert ("RETRAIN_REQUESTED", "BLOCKED_INSUFFICIENT_DATA") in actions_outcomes
    assert ("RETRAIN_REQUESTED", "INITIATED") in actions_outcomes
    assert ("QUALITY_CHECK", "PASSED") in actions_outcomes
    assert ("PROMOTE", "DEPLOYED") in actions_outcomes
    assert agent.active_model is not None and agent.active_model.model_version == "nvda-v2"
