"""CPU-friendly calibrated binary direction classifiers for NVDA."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FROZEN_POLICY


@dataclass
class ModelSpec:
    name: str
    blend_lr_weight: float
    shrinkage: float


CANDIDATE_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(name="logistic_l2", blend_lr_weight=1.0, shrinkage=0.35),
    ModelSpec(name="hist_gbm", blend_lr_weight=0.0, shrinkage=0.55),
    ModelSpec(name="calibrated_blend", blend_lr_weight=0.70, shrinkage=0.40),
)


class CalibratedNVDAClassifier:
    """Regularized, base-rate-shrunk classifier optimized for Brier calibration."""

    def __init__(
        self,
        spec: ModelSpec = CANDIDATE_SPECS[2],
        random_state: int = 42,
    ) -> None:
        self.spec = spec
        self.random_state = random_state
        self.base_rate_: float = 0.5
        self.lr_pipe_: Pipeline | None = None
        self.gbm_: HistGradientBoostingClassifier | None = None
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CalibratedNVDAClassifier":
        self.feature_names_ = list(X.columns)
        y_arr = np.asarray(y, dtype=int)
        self.base_rate_ = float(
            np.clip(
                np.mean(y_arr),
                FROZEN_POLICY.prob_clip_min,
                FROZEN_POLICY.prob_clip_max,
            )
        )

        # Handle degenerate single-class edge case safely
        if len(np.unique(y_arr)) < 2:
            self.lr_pipe_ = None
            self.gbm_ = None
            return self

        if self.spec.blend_lr_weight > 0.0:
            self.lr_pipe_ = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "lr",
                        LogisticRegression(
                            C=0.10,
                            max_iter=1000,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )
            self.lr_pipe_.fit(X, y_arr)

        if self.spec.blend_lr_weight < 1.0:
            self.gbm_ = HistGradientBoostingClassifier(
                max_iter=50,
                max_depth=3,
                min_samples_leaf=25,
                l2_regularization=8.0,
                learning_rate=0.04,
                random_state=self.random_state,
            )
            self.gbm_.fit(X, y_arr)

        return self

    def predict_proba_up(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        if self.lr_pipe_ is None and self.gbm_ is None:
            return np.full(n, self.base_rate_, dtype=float)

        X_ordered = X[self.feature_names_]
        probs = np.zeros(n, dtype=float)
        if self.lr_pipe_ is not None:
            probs += self.spec.blend_lr_weight * self.lr_pipe_.predict_proba(X_ordered)[:, 1]
        if self.gbm_ is not None:
            probs += (1.0 - self.spec.blend_lr_weight) * self.gbm_.predict_proba(X_ordered)[:, 1]

        # Shrink toward causal training base rate to guard against Brier overconfidence
        shrunk = (1.0 - self.spec.shrinkage) * probs + self.spec.shrinkage * self.base_rate_
        return np.clip(shrunk, FROZEN_POLICY.prob_clip_min, FROZEN_POLICY.prob_clip_max)
