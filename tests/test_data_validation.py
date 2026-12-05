"""Tests for OHLCV data quality validation, normalization, and canonical SHA-256."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from src.data.validator import (
    canonical_bars_sha256,
    load_csv_bars,
    merge_authoritative_snapshot,
    validate_bars,
)


def _sample_bars() -> list[dict]:
    return [
        {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0, "volume": 200000000},
        {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000},
        {"date": "2025-03-07", "open": 123.0, "high": 126.0, "low": 122.0, "close": 125.0, "volume": 0},
    ]


def test_real_nvda_csv_is_valid() -> None:
    csv_path = Path("data/nvda.csv")
    assert csv_path.exists()
    bars = load_csv_bars(csv_path)
    assert len(bars) >= 980
    vr = validate_bars(bars)
    assert vr.valid, f"Unexpected validation errors: {vr.errors}"
    assert vr.dataframe is not None
    assert list(vr.dataframe.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert vr.data_sha256 is not None and len(vr.data_sha256) == 64


def test_zero_volume_is_allowed() -> None:
    bars = _sample_bars()
    vr = validate_bars(bars, expected_as_of="2025-03-07")
    assert vr.valid


def test_rejects_malformed_ohlcv_variants() -> None:
    # Null close
    b1 = _sample_bars()
    b1[-1]["close"] = None
    assert not validate_bars(b1).valid

    # Negative volume
    b2 = _sample_bars()
    b2[-1]["volume"] = -10
    assert not validate_bars(b2).valid

    # Fractional volume
    b3 = _sample_bars()
    b3[-1]["volume"] = 100.5
    assert not validate_bars(b3).valid

    # Invalid OHLC ordering (high < close)
    b4 = _sample_bars()
    b4[-1]["high"] = 121.0
    assert not validate_bars(b4).valid

    # Duplicate date
    b5 = _sample_bars()
    b5.append(copy.deepcopy(b5[-1]))
    assert not validate_bars(b5).valid

    # Non-chronological dates
    b6 = list(reversed(_sample_bars()))
    assert not validate_bars(b6).valid

    # NaN price -> invalid AND canonical sha256 becomes None
    b7 = _sample_bars()
    b7[-1]["open"] = math.nan
    vr7 = validate_bars(b7)
    assert not vr7.valid
    assert vr7.data_sha256 is None

    # Future bar beyond expected_as_of
    vr8 = validate_bars(_sample_bars(), expected_as_of="2025-03-06")
    assert not vr8.valid


def test_canonical_sha256_matches_contract_reference() -> None:
    bars = _sample_bars()
    shuffled = [bars[2], bars[0], bars[1]]
    expected_bytes = json.dumps(
        sorted(shuffled, key=lambda b: b["date"]),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    expected_hash = hashlib.sha256(expected_bytes).hexdigest()
    assert canonical_bars_sha256(shuffled) == expected_hash
    assert canonical_bars_sha256(bars) == expected_hash


def test_merge_authoritative_snapshot_repairs_earlier_bar() -> None:
    hist = _sample_bars()
    # Snapshot covers 2025-03-06..2025-03-10 with repaired 2025-03-07 close
    snap = [
        {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000},
        {"date": "2025-03-07", "open": 123.0, "high": 127.0, "low": 122.0, "close": 126.5, "volume": 230000000},
        {"date": "2025-03-10", "open": 126.5, "high": 128.0, "low": 124.0, "close": 125.0, "volume": 250000000},
    ]
    merged = merge_authoritative_snapshot(hist, snap)
    assert [b["date"] for b in merged] == ["2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10"]
    assert merged[2]["close"] == 126.5  # authoritative repair applied
    assert merged[0]["date"] == "2025-03-05"  # earlier valid history preserved
