"""Frozen quality gate for candidate model promotion and rejection."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.config import FROZEN_POLICY


@dataclass
class GateDecision:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    candidate_metrics: dict[str, Any] = field(default_factory=dict)
    incumbent_metrics: dict[str, Any] | None = None
    criteria: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "candidate_metrics": self.candidate_metrics,
            "incumbent_metrics": self.incumbent_metrics,
            "criteria": self.criteria,
        }


def evaluate_quality_gate(
    candidate_metrics: dict[str, Any],
    candidate_oof_probs: np.ndarray,
    incumbent_metrics: dict[str, Any] | None = None,
    trigger_reason: str = "scheduled",
) -> GateDecision:
    """Evaluate a newly trained candidate against frozen promotion criteria."""
    reasons: list[str] = []
    probs = np.asarray(candidate_oof_probs, dtype=float)

    n_val = int(candidate_metrics.get("n_val_samples", len(probs)))
    brier = float(candidate_metrics.get("brier_score", 1.0))

    criteria = {
        "min_validation_transitions": FROZEN_POLICY.min_validation_transitions,
        "gate_max_brier": FROZEN_POLICY.gate_max_brier,
        "gate_max_regression_vs_incumbent": FROZEN_POLICY.gate_max_regression_vs_incumbent,
        "gate_min_prob_std": FROZEN_POLICY.gate_min_prob_std,
        "gate_min_prob_mean": FROZEN_POLICY.gate_min_prob_mean,
        "gate_max_prob_mean": FROZEN_POLICY.gate_max_prob_mean,
        "trigger_reason": trigger_reason,
    }

    if n_val < FROZEN_POLICY.min_validation_transitions:
        reasons.append(
            f"insufficient validation transitions: {n_val} < {FROZEN_POLICY.min_validation_transitions}"
        )

    if len(probs) == 0 or not np.isfinite(probs).all():
        reasons.append("candidate probabilities contain non-finite values or are empty")
    else:
        if float(np.min(probs)) < 0.0 or float(np.max(probs)) > 1.0:
            reasons.append("candidate probabilities fall outside [0, 1]")
        prob_std = float(np.std(probs))
        prob_mean = float(np.mean(probs))
        if prob_std < FROZEN_POLICY.gate_min_prob_std:
            reasons.append(
                f"degenerate probability spread: std={prob_std:.6f} < {FROZEN_POLICY.gate_min_prob_std}"
            )
        if not (FROZEN_POLICY.gate_min_prob_mean <= prob_mean <= FROZEN_POLICY.gate_max_prob_mean):
            reasons.append(
                f"extreme mean probability: mean={prob_mean:.4f} outside "
                f"[{FROZEN_POLICY.gate_min_prob_mean}, {FROZEN_POLICY.gate_max_prob_mean}]"
            )

    if not np.isfinite(brier) or brier > FROZEN_POLICY.gate_max_brier:
        reasons.append(
            f"candidate walk-forward Brier {brier:.5f} exceeds ceiling {FROZEN_POLICY.gate_max_brier:.5f}"
        )

    if incumbent_metrics is not None and "brier_score" in incumbent_metrics:
        inc_brier = float(incumbent_metrics["brier_score"])
        max_allowed = inc_brier + FROZEN_POLICY.gate_max_regression_vs_incumbent
        if brier > max_allowed:
            reasons.append(
                f"candidate Brier {brier:.5f} regresses beyond incumbent {inc_brier:.5f} "
                f"(max allowed {max_allowed:.5f})"
            )

    return GateDecision(
        passed=(len(reasons) == 0),
        reasons=reasons if reasons else ["all_frozen_quality_checks_passed"],
        candidate_metrics=candidate_metrics,
        incumbent_metrics=incumbent_metrics,
        criteria=criteria,
    )
