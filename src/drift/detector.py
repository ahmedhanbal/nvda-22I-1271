"""Empirically calibrated statistical drift and matured prediction bias detector."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import FROZEN_POLICY
from src.data.features import compute_causal_features

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DriftSignal:
    name: str
    statistic: float
    threshold: float
    severe: bool
    detail: str


@dataclass
class DriftReport:
    drift_detected: bool
    evaluated: bool = True
    status_reason: str = "ok"
    drift_type: str = "NONE"
    moderate_warning: bool = False
    severe: bool = False
    signal_count: int = 0
    triggered_by: str | None = None
    triggered_statistic: float | None = None
    triggered_threshold: float | None = None
    reasons: list[str] = field(default_factory=list)
    max_psi: float = 0.0
    psi_by_feature: dict[str, float] = field(default_factory=dict)
    vol_ratio: float = 1.0
    return_z: float = 0.0
    matured_count: int = 0
    matured_brier: float | None = None
    calibration_bias: float | None = None
    window: int = FROZEN_POLICY.drift_window
    thresholds: dict[str, float] = field(default_factory=dict)

    def to_details(self) -> dict[str, Any]:
        # Report the actual triggering signal's statistic & threshold so evidence is always consistent
        rep_stat = (
            self.triggered_statistic if self.triggered_statistic is not None else self.max_psi
        )
        rep_thresh = (
            self.triggered_threshold
            if self.triggered_threshold is not None
            else FROZEN_POLICY.drift_psi_threshold
        )
        return {
            "evaluated": self.evaluated,
            "status_reason": self.status_reason,
            "drift_detected": self.drift_detected,
            "drift_type": self.drift_type,
            "severity": "SEVERE" if self.severe else ("MODERATE" if self.signal_count > 0 else "NONE"),
            "moderate_warning": self.moderate_warning,
            "severe": self.severe,
            "signal_count": self.signal_count,
            "triggered_by": self.triggered_by,
            "statistic": round(float(rep_stat), 6),
            "threshold": round(float(rep_thresh), 6),
            "reasons": self.reasons,
            "max_psi": round(self.max_psi, 6),
            "psi_by_feature": {k: round(v, 6) for k, v in self.psi_by_feature.items()},
            "vol_ratio": round(self.vol_ratio, 6),
            "return_z": round(self.return_z, 6),
            "matured_count": self.matured_count,
            "matured_brier": round(self.matured_brier, 6) if self.matured_brier is not None else None,
            "calibration_bias": (
                round(self.calibration_bias, 6) if self.calibration_bias is not None else None
            ),
            "window": self.window,
            "thresholds": self.thresholds,
        }

    def format_concise_summary(self) -> str:
        """One-line human-readable drift summary for alerts and traces."""
        sev = "SEVERE" if self.severe else ("MODERATE" if self.signal_count > 0 else "NONE")
        trig = (
            f"{self.triggered_by} ({self.triggered_statistic:.3f} vs {self.triggered_threshold:.3f})"
            if self.triggered_by and self.triggered_statistic is not None and self.triggered_threshold is not None
            else "none"
        )
        parts = [
            f"PSI={self.max_psi:.2f}",
            f"VolRatio={self.vol_ratio:.2f}x",
            f"RetZ={self.return_z:.2f}",
        ]
        if self.matured_brier is not None:
            parts.append(f"Brier={self.matured_brier:.3f} (n={self.matured_count})")
        if self.calibration_bias is not None:
            parts.append(f"CalBias={self.calibration_bias:.3f}")
        return f"{self.drift_type} | {sev} | Trigger: {trig} | " + ", ".join(parts)


def _compute_psi(values: np.ndarray, edges: list[float], expected_props: list[float]) -> float:
    """Compute Laplace-smoothed PSI with clipping so out-of-range shifts are never dropped."""
    if len(values) == 0:
        raise ValueError("Cannot compute PSI on empty observation array.")
    edge_arr = np.asarray(edges, dtype=float)
    exp_raw = np.asarray(expected_props, dtype=float)
    if len(edge_arr) < 2 or len(exp_raw) != len(edge_arr) - 1:
        raise ValueError(
            f"Malformed PSI reference spec: {len(edge_arr)} edges vs {len(exp_raw)} expected bins."
        )

    # Clip values strictly inside [edges[0], edges[-1]] so extreme shifts count in outer bins
    clipped = np.clip(values, edge_arr[0], edge_arr[-1])
    counts, _ = np.histogram(clipped, bins=edge_arr)

    alpha = FROZEN_POLICY.drift_psi_laplace_alpha
    actual_props = (counts + alpha) / float(np.sum(counts) + alpha * len(counts))
    exp = np.clip(exp_raw, 1e-6, None)
    exp = exp / float(np.sum(exp))

    psi = float(np.sum((actual_props - exp) * np.log(actual_props / exp)))
    return max(0.0, psi) if math.isfinite(psi) else 0.0


def evaluate_drift(
    valid_df: pd.DataFrame,
    reference_stats: dict[str, Any],
    matured_outcomes: list[tuple[float, int]] | None = None,
) -> DriftReport:
    """Evaluate feature/regime drift and matured prediction bias on validated bars."""
    ref_brier = float(reference_stats.get("ref_brier_score", 0.25)) if reference_stats else 0.25
    brier_threshold = max(
        FROZEN_POLICY.bias_brier_threshold,
        ref_brier + FROZEN_POLICY.bias_brier_margin_over_ref,
    )
    thresholds = {
        "psi_threshold": FROZEN_POLICY.drift_psi_threshold,
        "psi_severe_threshold": FROZEN_POLICY.drift_psi_severe_threshold,
        "vol_ratio_high": FROZEN_POLICY.drift_vol_ratio_high,
        "vol_ratio_severe_high": FROZEN_POLICY.drift_vol_ratio_severe_high,
        "vol_ratio_low": FROZEN_POLICY.drift_vol_ratio_low,
        "vol_ratio_severe_low": FROZEN_POLICY.drift_vol_ratio_severe_low,
        "return_z_threshold": FROZEN_POLICY.drift_return_z_threshold,
        "return_z_severe_threshold": FROZEN_POLICY.drift_return_z_severe_threshold,
        "bias_min_matured": float(FROZEN_POLICY.bias_min_matured),
        "bias_brier_threshold": round(brier_threshold, 6),
        "bias_calibration_abs_threshold": FROZEN_POLICY.bias_calibration_abs_threshold,
    }

    window = FROZEN_POLICY.drift_window
    feats = compute_causal_features(valid_df).dropna()
    matured_list = matured_outcomes or []
    matured_count = len(matured_list)

    if not reference_stats:
        return DriftReport(
            drift_detected=False,
            evaluated=False,
            status_reason="missing_reference_stats",
            reasons=["missing_reference_stats"],
            matured_count=matured_count,
            window=window,
            thresholds=thresholds,
        )

    if len(feats) < window:
        return DriftReport(
            drift_detected=False,
            evaluated=False,
            status_reason="insufficient_window",
            reasons=[f"insufficient_window:have={len(feats)}<required={window}"],
            matured_count=matured_count,
            window=window,
            thresholds=thresholds,
        )

    signals: list[DriftSignal] = []
    psi_by_feature: dict[str, float] = {}
    max_psi = 0.0
    vol_ratio = 1.0
    return_z = 0.0

    recent = feats.iloc[-window:]
    psi_bins = reference_stats.get("psi_bins", {})
    for col, spec in psi_bins.items():
        if col in recent.columns:
            vals = recent[col].astype(float).to_numpy()
            try:
                psi = _compute_psi(vals, spec["edges"], spec["expected_props"])
            except ValueError as exc:
                logger.error("Invalid PSI reference stats for %s: %s", col, exc)
                return DriftReport(
                    drift_detected=False,
                    evaluated=False,
                    status_reason="invalid_reference_stats",
                    reasons=[f"invalid_reference_stats:{col}:{exc}"],
                    matured_count=matured_count,
                    window=window,
                    thresholds=thresholds,
                )
            psi_by_feature[col] = psi
            max_psi = max(max_psi, psi)

    if max_psi >= FROZEN_POLICY.drift_psi_threshold:
        is_sev = max_psi >= FROZEN_POLICY.drift_psi_severe_threshold
        signals.append(
            DriftSignal(
                name="feature_psi_drift",
                statistic=max_psi,
                threshold=(
                    FROZEN_POLICY.drift_psi_severe_threshold
                    if is_sev
                    else FROZEN_POLICY.drift_psi_threshold
                ),
                severe=is_sev,
                detail=f"feature_psi_drift:max_psi={max_psi:.4f}>={FROZEN_POLICY.drift_psi_threshold}",
            )
        )

    # Use 5-day rolling median of vol_20d to damp single-bar spikes while preserving responsiveness
    ref_vol = float(reference_stats.get("ref_median_vol_20d", 0.02))
    recent_vol_med = float(np.median(recent["vol_20d"].iloc[-5:].to_numpy()))
    if ref_vol > 0 and math.isfinite(recent_vol_med):
        vol_ratio = recent_vol_med / ref_vol
        if vol_ratio >= FROZEN_POLICY.drift_vol_ratio_high:
            is_sev = vol_ratio >= FROZEN_POLICY.drift_vol_ratio_severe_high
            signals.append(
                DriftSignal(
                    name="volatility_spike",
                    statistic=vol_ratio,
                    threshold=(
                        FROZEN_POLICY.drift_vol_ratio_severe_high
                        if is_sev
                        else FROZEN_POLICY.drift_vol_ratio_high
                    ),
                    severe=is_sev,
                    detail=f"volatility_spike:ratio={vol_ratio:.3f}>={FROZEN_POLICY.drift_vol_ratio_high}",
                )
            )
        elif vol_ratio <= FROZEN_POLICY.drift_vol_ratio_low:
            is_sev = vol_ratio <= FROZEN_POLICY.drift_vol_ratio_severe_low
            signals.append(
                DriftSignal(
                    name="volatility_collapse",
                    statistic=vol_ratio,
                    threshold=(
                        FROZEN_POLICY.drift_vol_ratio_severe_low
                        if is_sev
                        else FROZEN_POLICY.drift_vol_ratio_low
                    ),
                    severe=is_sev,
                    detail=f"volatility_collapse:ratio={vol_ratio:.3f}<={FROZEN_POLICY.drift_vol_ratio_low}",
                )
            )

    ref_mean = float(reference_stats.get("ref_mean_ret_1d", 0.0))
    ref_std = float(reference_stats.get("ref_std_ret_1d", 0.02))
    recent_mean = float(recent["ret_1d"].mean())
    se = ref_std / math.sqrt(window)
    if se > 0 and math.isfinite(recent_mean):
        return_z = abs(recent_mean - ref_mean) / se
        if return_z >= FROZEN_POLICY.drift_return_z_threshold:
            is_sev = return_z >= FROZEN_POLICY.drift_return_z_severe_threshold
            signals.append(
                DriftSignal(
                    name="return_mean_shift",
                    statistic=return_z,
                    threshold=(
                        FROZEN_POLICY.drift_return_z_severe_threshold
                        if is_sev
                        else FROZEN_POLICY.drift_return_z_threshold
                    ),
                    severe=is_sev,
                    detail=f"return_mean_shift:z={return_z:.3f}>={FROZEN_POLICY.drift_return_z_threshold}",
                )
            )

    matured_brier: float | None = None
    calibration_bias: float | None = None
    if matured_count >= FROZEN_POLICY.bias_min_matured:
        tail = matured_list[-FROZEN_POLICY.bias_min_matured :]
        probs = np.array([p for p, _ in tail], dtype=float)
        ys = np.array([y for _, y in tail], dtype=float)
        matured_brier = float(np.mean((probs - ys) ** 2))
        calibration_bias = float(abs(np.mean(probs) - np.mean(ys)))
        if matured_brier >= brier_threshold:
            signals.append(
                DriftSignal(
                    name="matured_brier_degradation",
                    statistic=matured_brier,
                    threshold=brier_threshold,
                    severe=True,
                    detail=f"matured_brier_degradation:{matured_brier:.4f}>={brier_threshold:.4f}",
                )
            )
        if calibration_bias >= FROZEN_POLICY.bias_calibration_abs_threshold:
            signals.append(
                DriftSignal(
                    name="calibration_bias_shift",
                    statistic=calibration_bias,
                    threshold=FROZEN_POLICY.bias_calibration_abs_threshold,
                    severe=True,
                    detail=(
                        f"calibration_bias_shift:{calibration_bias:.4f}"
                        f">={FROZEN_POLICY.bias_calibration_abs_threshold}"
                    ),
                )
            )

    any_severe = any(s.severe for s in signals)
    signal_count = len(signals)
    # Actionable immediately on any severe breach or >=2 independent moderate signals
    drift_detected = any_severe or (signal_count >= 2)
    moderate_warning = (not drift_detected) and (signal_count == 1)

    data_signal_names = {"feature_psi_drift", "volatility_spike", "volatility_collapse", "return_mean_shift"}
    concept_signal_names = {"matured_brier_degradation", "calibration_bias_shift"}
    has_data = any(s.name in data_signal_names for s in signals)
    has_concept = any(s.name in concept_signal_names for s in signals)
    if has_data and has_concept:
        drift_type = "DATA_AND_CONCEPT_DRIFT"
    elif has_concept:
        drift_type = "CONCEPT_BIAS_DRIFT"
    elif has_data:
        drift_type = "DATA_DRIFT"
    else:
        drift_type = "NONE"

    primary: DriftSignal | None = None
    if signals:
        # Prioritize severe signals first so evidence statistic/threshold matches primary cause
        ordered = sorted(signals, key=lambda s: (not s.severe, s.name))
        primary = ordered[0]

    return DriftReport(
        drift_detected=drift_detected,
        evaluated=True,
        status_reason="drift_detected" if drift_detected else ("moderate_warning" if moderate_warning else "ok"),
        drift_type=drift_type,
        moderate_warning=moderate_warning,
        severe=any_severe,
        signal_count=signal_count,
        triggered_by=primary.name if primary else None,
        triggered_statistic=primary.statistic if primary else None,
        triggered_threshold=primary.threshold if primary else None,
        reasons=[s.detail for s in signals],
        max_psi=max_psi,
        psi_by_feature=psi_by_feature,
        vol_ratio=vol_ratio,
        return_z=return_z,
        matured_count=matured_count,
        matured_brier=matured_brier,
        calibration_bias=calibration_bias,
        window=window,
        thresholds=thresholds,
    )
