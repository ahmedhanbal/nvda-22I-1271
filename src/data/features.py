"""Strictly causal past-only feature engineering and supervised target builder."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1d",
    "ret_2d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_5d",
    "vol_10d",
    "vol_20d",
    "vol_ratio_5_20",
    "hl_range",
    "co_body",
    "close_pos",
    "overnight_gap",
    "ema_spread_5_20",
    "price_sma20_ratio",
    "rsi_14",
    "vol_log_z20",
)


@dataclass
class SupervisedDataset:
    X: pd.DataFrame
    y: np.ndarray
    feature_dates: np.ndarray
    label_dates: np.ndarray
    trained_through: str


def compute_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only OHLCV features at every trading session t.

    Guarantee: row t depends ONLY on rows 0..t (zero future lookahead).
    """
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    log_close = np.log(close)
    ret_1d = log_close - log_close.shift(1)
    ret_2d = log_close - log_close.shift(2)
    ret_3d = log_close - log_close.shift(3)
    ret_5d = log_close - log_close.shift(5)
    ret_10d = log_close - log_close.shift(10)
    ret_20d = log_close - log_close.shift(20)

    vol_5d = ret_1d.rolling(5, min_periods=5).std(ddof=0)
    vol_10d = ret_1d.rolling(10, min_periods=10).std(ddof=0)
    vol_20d = ret_1d.rolling(20, min_periods=20).std(ddof=0)
    vol_ratio_5_20 = vol_5d / (vol_20d + 1e-8)

    hl_range = (high - low) / (close + 1e-8)
    co_body = (close - open_) / (open_ + 1e-8)
    close_pos = (close - low) / (high - low + 1e-8)
    overnight_gap = (open_ - close.shift(1)) / (close.shift(1) + 1e-8)

    ema_5 = close.ewm(span=5, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_spread_5_20 = (ema_5 / (ema_20 + 1e-8)) - 1.0

    sma_20 = close.rolling(20, min_periods=20).mean()
    price_sma20_ratio = (close / (sma_20 + 1e-8)) - 1.0

    # Causal 14-day RSI mapped to [-1, 1]
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    rs = gain / (loss + 1e-8)
    rsi_14 = ((100.0 - (100.0 / (1.0 + rs))) - 50.0) / 50.0

    log_vol = np.log1p(volume.clip(lower=0.0))
    vol_mean_20 = log_vol.rolling(20, min_periods=20).mean()
    vol_std_20 = log_vol.rolling(20, min_periods=20).std(ddof=0)
    vol_log_z20 = ((log_vol - vol_mean_20) / (vol_std_20 + 1e-6)).clip(-5.0, 5.0)

    feats = pd.DataFrame(
        {
            "ret_1d": ret_1d,
            "ret_2d": ret_2d,
            "ret_3d": ret_3d,
            "ret_5d": ret_5d,
            "ret_10d": ret_10d,
            "ret_20d": ret_20d,
            "vol_5d": vol_5d,
            "vol_10d": vol_10d,
            "vol_20d": vol_20d,
            "vol_ratio_5_20": vol_ratio_5_20,
            "hl_range": hl_range,
            "co_body": co_body,
            "close_pos": close_pos,
            "overnight_gap": overnight_gap,
            "ema_spread_5_20": ema_spread_5_20,
            "price_sma20_ratio": price_sma20_ratio,
            "rsi_14": rsi_14,
            "vol_log_z20": vol_log_z20,
        },
        index=df.index,
    )
    return feats[list(FEATURE_COLUMNS)]


def build_supervised_dataset(df: pd.DataFrame) -> SupervisedDataset:
    """Build strictly chronological supervised (X, y) excluding the unlabeled final row.

    Label y[t] = 1 iff close[t+1] > close[t] (ties -> 0).
    trained_through is the latest label date (date[t+1]), guaranteed <= latest visible bar date.
    """
    if len(df) < 25:
        raise ValueError(f"Insufficient bars to build supervised dataset: {len(df)}")

    feats = compute_causal_features(df)
    next_close = df["close"].astype(float).shift(-1)
    next_date = df["date"].astype(str).shift(-1)

    # Strictly drop the final row (next_close is NaN) and initial warm-up rows
    valid_mask = feats.notna().all(axis=1) & next_close.notna() & next_date.notna()
    X = feats.loc[valid_mask].reset_index(drop=True)
    y = (next_close.loc[valid_mask].values > df.loc[valid_mask, "close"].astype(float).values).astype(int)
    feature_dates = df.loc[valid_mask, "date"].astype(str).values
    label_dates = next_date.loc[valid_mask].astype(str).values

    if len(X) == 0:
        raise ValueError("No valid supervised rows after warm-up and label alignment.")

    trained_through = str(label_dates[-1])
    return SupervisedDataset(
        X=X,
        y=y,
        feature_dates=feature_dates,
        label_dates=label_dates,
        trained_through=trained_through,
    )


def build_latest_feature_row(df: pd.DataFrame) -> pd.DataFrame:
    """Return the single causal feature vector for the final visible bar (as_of)."""
    feats = compute_causal_features(df)
    latest = feats.iloc[[-1]].copy()
    if not np.isfinite(latest.to_numpy()).all():
        raise ValueError("Latest bar has incomplete/non-finite causal features (insufficient history).")
    return latest


def causal_baseline_probabilities(
    df: pd.DataFrame,
    target_indices: np.ndarray,
    window: int = 60,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> np.ndarray:
    """Compute exact rubric causal baseline probability for each supervised index.

    Baseline probability at session t is the historical UP fraction over up to
    `window` valid canonical visible labeled transitions strictly completed on
    or before session t, clipped to [clip_min, clip_max].
    """
    closes = df["close"].astype(float).values
    # transition j is (close[j] -> close[j+1]), which becomes known at session j+1
    transitions_up = (closes[1:] > closes[:-1]).astype(float)
    probs = np.empty(len(target_indices), dtype=float)
    for out_i, row_idx in enumerate(target_indices):
        # At session `row_idx`, known transitions are indices 0 .. row_idx-1 (len = row_idx)
        n_known = int(row_idx)
        if n_known <= 0:
            p = 0.5
        else:
            start = max(0, n_known - window)
            p = float(np.mean(transitions_up[start:n_known]))
        probs[out_i] = float(np.clip(p, clip_min, clip_max))
    return probs
