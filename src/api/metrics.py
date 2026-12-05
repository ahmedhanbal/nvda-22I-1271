"""Prometheus metrics matching the exact NVDA integration contract."""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

# Required contract metrics (exact names & label sets)
NVDA_PREDICTIONS_TOTAL = Counter(
    "nvda_predictions_total",
    "Total accepted NVDA prediction records by status.",
    ["status"],
)
NVDA_DATA_VALIDATION_FAILURES_TOTAL = Counter(
    "nvda_data_validation_failures_total",
    "Total OHLCV data validation failures encountered.",
)
NVDA_DRIFT_DETECTED = Gauge(
    "nvda_drift_detected",
    "Whether statistical data or prediction-bias drift is currently detected (0 or 1).",
)
NVDA_MODEL_RETRAINS_TOTAL = Counter(
    "nvda_model_retrains_total",
    "Total autonomous or manual model retraining outcomes.",
    ["outcome"],
)
NVDA_PREDICTION_LATENCY_SECONDS = Histogram(
    "nvda_prediction_latency_seconds",
    "Event processing duration in seconds (excluding polling wait).",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
NVDA_SUBMISSION_FAILURES_TOTAL = Counter(
    "nvda_submission_failures_total",
    "Total failed submission attempts to central market API.",
)

# Additional operational observability metrics
NVDA_DRIFT_MAX_PSI = Gauge(
    "nvda_drift_max_psi",
    "Latest maximum Population Stability Index across monitored features.",
)
NVDA_DRIFT_VOL_RATIO = Gauge(
    "nvda_drift_vol_ratio",
    "Latest 20-day realized volatility ratio versus training reference.",
)
NVDA_MATURED_BRIER_SCORE = Gauge(
    "nvda_matured_brier_score",
    "Rolling matured-outcome Brier score on settled forecasts.",
)
NVDA_EVIDENCE_QUEUE_PENDING = Gauge(
    "nvda_evidence_queue_pending",
    "Number of operational evidence events pending central delivery.",
)
NVDA_LAST_POLL_TIMESTAMP = Gauge(
    "nvda_last_poll_timestamp_seconds",
    "Unix timestamp of the most recent replay session poll.",
)


def init_metrics() -> None:
    """Pre-initialize labeled series so Prometheus/Grafana observe clean series before first event."""
    NVDA_PREDICTIONS_TOTAL.labels(status="PREDICTED").inc(0)
    NVDA_PREDICTIONS_TOTAL.labels(status="ABSTAINED").inc(0)
    NVDA_MODEL_RETRAINS_TOTAL.labels(outcome="promoted").inc(0)
    NVDA_MODEL_RETRAINS_TOTAL.labels(outcome="rejected").inc(0)
    NVDA_MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc(0)
    NVDA_DRIFT_DETECTED.set(0)
    NVDA_DRIFT_MAX_PSI.set(0.0)
    NVDA_DRIFT_VOL_RATIO.set(1.0)
    NVDA_EVIDENCE_QUEUE_PENDING.set(0)


def render_prometheus_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
