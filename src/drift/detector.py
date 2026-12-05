"""Statistical drift and matured prediction bias detector."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import FROZEN_POLICY
from src.data.features import compute_causal_features


@dataclass
class DriftReport:
    drift_detected: bool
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
        return {
            "drift_detected": self.drift_detected,
            "reasons": self.reasons,
            "statistic": round(self.max_psi, 6),
            "threshold": FROZEN_POLICY.drift_psi_threshold,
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


def _compute_psi(values: np.ndarray, edges: list[float], expected_props: list[float]) -> float:
    if len(values) == 0 or len(edges) < 2:
        return 0.0
    counts, _ = np.histogram(values, bins=np.asarray(edges, dtype=float))
    actual_props = (counts + 1e-6) / float(np.sum(counts) + 1e-6 * len(counts))
    exp = np.asarray(expected_props, dtype=float)
    if len(exp) != len(actual_props):
        return 0.0
    psi = float(np.sum((actual_props - exp) * np.log(actual_props / exp)))
    return max(0.0, psi) if math.isfinite(psi) else 0.0


def evaluate_drift(
    valid_df: pd.DataFrame,
    reference_stats: dict[str, Any],
    matured_outcomes: list[tuple[float, int]] | None = None,
) -> DriftReport:
    """Evaluate feature/regime drift and matured prediction bias on validated bars."""
    thresholds = {
        "psi_threshold": FROZEN_POLICY.drift_psi_threshold,
        "vol_ratio_high": FROZEN_POLICY.drift_vol_ratio_high,
        "vol_ratio_low": FROZEN_POLICY.drift_vol_ratio_low,
        "return_z_threshold": FROZEN_POLICY.drift_return_z_threshold,
        "bias_min_matured": float(FROZEN_POLICY.bias_min_matured),
        "bias_brier_threshold": FROZEN_POLICY.bias_brier_threshold,
        "bias_calibration_abs_threshold": FROZEN_POLICY.bias_calibration_abs_threshold,
    }

    reasons: list[str] = []
    window = FROZEN_POLICY.drift_window
    feats = compute_causal_features(valid_df).dropna()

    psi_by_feature: dict[str, float] = {}
    max_psi = 0.0
    vol_ratio = 1.0
    return_z = 0.0

    if len(feats) >= window and reference_stats:
        recent = feats.iloc[-window:]
        psi_bins = reference_stats.get("psi_bins", {})
        for col, spec in psi_bins.items():
            if col in recent.columns:
                vals = recent[col].astype(float).to_numpy()
                psi = _compute_psi(vals, spec["edges"], spec["expected_props"])
                psi_by_feature[col] = psi
                max_psi = max(max_psi, psi)

        if max_psi >= FROZEN_POLICY.drift_psi_threshold:
            reasons.append(
                f"feature_psi_drift:max_psi={max_psi:.4f}>={FROZEN_POLICY.drift_psi_threshold}"
            )

        ref_vol = float(reference_stats.get("ref_median_vol_20d", 0.02))
        recent_vol = float(recent["vol_20d"].iloc[-1])
        if ref_vol > 0 and math.isfinite(recent_vol):
            vol_ratio = recent_vol / ref_vol
            if vol_ratio >= FROZEN_POLICY.drift_vol_ratio_high:
                reasons.append(
                    f"volatility_spike:ratio={vol_ratio:.3f}>={FROZEN_POLICY.drift_vol_ratio_high}"
                )
            elif vol_ratio <= FROZEN_POLICY.drift_vol_ratio_low:
                reasons.append(
                    f"volatility_collapse:ratio={vol_ratio:.3f}<={FROZEN_POLICY.drift_vol_ratio_low}"
                )

        ref_mean = float(reference_stats.get("ref_mean_ret_1d", 0.0))
        ref_std = float(reference_stats.get("ref_std_ret_1d", 0.02))
        recent_mean = float(recent["ret_1d"].mean())
        se = ref_std / math.sqrt(window)
        if se > 0 and math.isfinite(recent_mean):
            return_z = abs(recent_mean - ref_mean) / se
            if return_z >= FROZEN_POLICY.drift_return_z_threshold:
                reasons.append(
                    f"return_mean_shift:z={return_z:.3f}>={FROZEN_POLICY.drift_return_z_threshold}"
                )

    matured_list = matured_outcomes or []
    matured_count = len(matured_list)
    matured_brier: float | None = None
    calibration_bias: float | None = None

    if matured_count >= FROZEN_POLICY.bias_min_matured:
        tail = matured_list[-FROZEN_POLICY.bias_min_matured :]
        probs = np.array([p for p, _ in tail], dtype=float)
        ys = np.array([y for _, y in tail], dtype=float)
        matured_brier = float(np.mean((probs - ys) ** 2))
        calibration_bias = float(abs(np.mean(probs) - np.mean(ys)))
        if matured_brier >= FROZEN_POLICY.bias_brier_threshold:
            reasons.append(
                f"matured_brier_degradation:{matured_brier:.4f}>={FROZEN_POLICY.bias_brier_threshold}"
            )
        if calibration_bias >= FROZEN_POLICY.bias_calibration_abs_threshold:
            reasons.append(
                f"calibration_bias_shift:{calibration_bias:.4f}>={FROZEN_POLICY.bias_calibration_abs_threshold}"
            )

    return DriftReport(
        drift_detected=(len(reasons) > 0),
        reasons=reasons,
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
