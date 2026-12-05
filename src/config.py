"""Runtime environment configuration and frozen operational policy constants."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrozenPolicy:
    """Frozen ML, drift, and quality-gate criteria.

    These constants are compiled into the submitted source and CANNOT be
    overridden by runtime environment variables during replay.
    """

    # Data & feature minimum requirements
    min_bars_for_prediction: int = 30
    min_labeled_rows_for_retrain: int = 120
    min_validation_transitions: int = 40

    # Causal baseline definition (matches evaluation rubric specification)
    baseline_window: int = 60
    baseline_clip_min: float = 0.05
    baseline_clip_max: float = 0.95

    # Feature / market regime drift thresholds (empirically calibrated on clean NVDA history)
    drift_window: int = 40
    drift_psi_bins: int = 5
    drift_psi_laplace_alpha: float = 1.0
    drift_psi_threshold: float = 0.85
    drift_psi_severe_threshold: float = 1.25
    drift_vol_ratio_high: float = 2.5
    drift_vol_ratio_severe_high: float = 3.2
    drift_vol_ratio_low: float = 0.35
    drift_vol_ratio_severe_low: float = 0.25
    drift_return_z_threshold: float = 3.2
    drift_return_z_severe_threshold: float = 4.0
    drift_persistence_events: int = 2
    retrain_cooldown_events: int = 3

    # Concept / prediction bias drift thresholds (on matured outcomes; >=2 SE at n=20)
    bias_min_matured: int = 20
    bias_brier_threshold: float = 0.275
    bias_brier_margin_over_ref: float = 0.03
    bias_calibration_abs_threshold: float = 0.25

    # Quality gate thresholds for candidate model promotion
    gate_max_brier: float = 0.255
    gate_max_regression_vs_incumbent: float = 0.005
    gate_min_prob_std: float = 0.002
    gate_min_prob_mean: float = 0.02
    gate_max_prob_mean: float = 0.98

    # Probability clipping safety bounds
    prob_clip_min: float = 0.05
    prob_clip_max: float = 0.95

    # Central evidence limits
    max_evidence_bytes: int = 65536
    max_evidence_id_len: int = 128


FROZEN_POLICY = FrozenPolicy()


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    models_dir: Path
    mlflow_tracking_uri: str
    slack_webhook_url: str

    @classmethod
    def from_env(cls) -> "Settings":
        roll_no = os.getenv("ROLL_NO", "22I-1271").strip()
        data_mode = os.getenv("DATA_MODE", "offline").strip().lower()
        dataset_path = Path(os.getenv("DATASET_PATH", "/data/nvda.csv"))
        raw_url = os.getenv("MARKET_API_URL", "").strip().rstrip("/")
        if raw_url.endswith("/v1"):
            raw_url = raw_url[:-3].rstrip("/")
        market_api_token = os.getenv("MARKET_API_TOKEN", "").strip()
        session_id = os.getenv("SESSION_ID", "").strip()

        raw_poll = os.getenv("POLL_SECONDS", "5").strip()
        try:
            poll_seconds = float(raw_poll)
        except ValueError as exc:
            raise ValueError(f"POLL_SECONDS must be a positive number, got {raw_poll!r}") from exc
        if poll_seconds <= 0:
            raise ValueError(f"POLL_SECONDS must be positive, got {poll_seconds}")

        raw_limit = os.getenv("BARS_LIMIT", "750").strip()
        try:
            bars_limit = int(raw_limit)
        except ValueError as exc:
            raise ValueError(f"BARS_LIMIT must be an integer 1..1500, got {raw_limit!r}") from exc
        if not (1 <= bars_limit <= 1500):
            raise ValueError(f"BARS_LIMIT must be in [1, 1500], got {bars_limit}")

        evidence_path = Path(os.getenv("EVIDENCE_PATH", "/evidence"))
        models_dir = Path(os.getenv("MODELS_DIR", "/models"))
        mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:////mlflow/mlflow.db").strip()
        slack_webhook_url = os.getenv("SLACK_WEBHOOK_URL", "").strip()

        return cls(
            roll_no=roll_no,
            data_mode=data_mode,
            dataset_path=dataset_path,
            market_api_url=raw_url,
            market_api_token=market_api_token,
            session_id=session_id,
            poll_seconds=poll_seconds,
            bars_limit=bars_limit,
            evidence_path=evidence_path,
            models_dir=models_dir,
            mlflow_tracking_uri=mlflow_tracking_uri,
            slack_webhook_url=slack_webhook_url,
        )

    def validate_for_mode(self) -> None:
        if not self.roll_no:
            raise ValueError("ROLL_NO must be set to a non-empty string.")
        if self.data_mode not in {"offline", "replay"}:
            raise ValueError(f"DATA_MODE must be 'offline' or 'replay', got {self.data_mode!r}")
        if self.data_mode == "replay":
            missing = []
            if not self.market_api_url:
                missing.append("MARKET_API_URL")
            if not self.market_api_token:
                missing.append("MARKET_API_TOKEN")
            if not self.session_id:
                missing.append("SESSION_ID")
            if missing:
                raise ValueError(
                    "Replay mode requires central API credentials/configuration; missing: "
                    + ", ".join(missing)
                )
