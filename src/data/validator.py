"""Strict OHLCV validation, normalization, and canonical SHA-256 snapshot hashing."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    row_count: int = 0
    latest_date: str | None = None
    data_sha256: str | None = None
    dataframe: pd.DataFrame | None = None


def canonical_bars_sha256(bars: Any) -> str | None:
    """Compute canonical SHA-256 of received bars per integration contract.

    Reference specification:
      sorted by date (stable for duplicate dates), recursively sorted keys,
      UTF-8, compact separators, no NaN.
    Returns None only if serialization fails (e.g., NaN/Inf or non-list).
    """
    if not isinstance(bars, list):
        return None
    try:
        sorted_bars = sorted(
            bars,
            key=lambda item: str(item.get("date", "")) if isinstance(item, dict) else "",
        )
        encoded = json.dumps(
            sorted_bars,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    except (TypeError, ValueError):
        return None


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _is_valid_nonneg_int(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, int):
        return val >= 0
    if isinstance(val, float):
        return math.isfinite(val) and val >= 0 and val.is_integer()
    return False


def validate_bars(
    bars: Any,
    expected_as_of: str | None = None,
) -> ValidationResult:
    """Validate an OHLCV bar sequence strictly against the NVDA contract."""
    data_hash = canonical_bars_sha256(bars)
    errors: list[str] = []

    if not isinstance(bars, list) or len(bars) == 0:
        return ValidationResult(
            valid=False,
            errors=["bars payload must be a non-empty list"],
            row_count=0,
            data_sha256=data_hash,
        )

    parsed_rows: list[dict[str, Any]] = []
    seen_dates: set[str] = set()
    prev_date: dt.date | None = None

    for idx, bar in enumerate(bars):
        if not isinstance(bar, dict):
            errors.append(f"row {idx}: bar must be a JSON object")
            continue

        missing = [c for c in REQUIRED_COLUMNS if c not in bar]
        if missing:
            errors.append(f"row {idx}: missing required columns {missing}")
            continue

        raw_date = bar["date"]
        if not isinstance(raw_date, str) or not DATE_RE.match(raw_date):
            errors.append(f"row {idx}: invalid ISO date {raw_date!r}")
            continue
        try:
            parsed_date = dt.date.fromisoformat(raw_date)
        except ValueError:
            errors.append(f"row {idx}: invalid calendar date {raw_date!r}")
            continue

        if raw_date in seen_dates:
            errors.append(f"row {idx}: duplicate date {raw_date}")
        seen_dates.add(raw_date)

        if prev_date is not None and parsed_date < prev_date:
            errors.append(
                f"row {idx}: non-chronological date {raw_date} after {prev_date.isoformat()}"
            )
        prev_date = parsed_date

        o, h, l, c, v = bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]
        price_ok = True
        for name, val in (("open", o), ("high", h), ("low", l), ("close", c)):
            if not _is_finite_number(val):
                errors.append(f"row {idx} ({raw_date}): {name} is not a finite number ({val!r})")
                price_ok = False
            elif float(val) <= 0.0:
                errors.append(f"row {idx} ({raw_date}): {name} must be positive ({val!r})")
                price_ok = False

        if price_ok:
            fo, fh, fl, fc = float(o), float(h), float(l), float(c)
            if fl > fh:
                errors.append(f"row {idx} ({raw_date}): low ({fl}) > high ({fh})")
            if not (fl <= fo <= fh):
                errors.append(f"row {idx} ({raw_date}): open ({fo}) outside [low={fl}, high={fh}]")
            if not (fl <= fc <= fh):
                errors.append(f"row {idx} ({raw_date}): close ({fc}) outside [low={fl}, high={fh}]")

        if not _is_valid_nonneg_int(v):
            errors.append(f"row {idx} ({raw_date}): volume must be non-negative integer ({v!r})")

        if not errors or price_ok:
            if price_ok and _is_valid_nonneg_int(v):
                parsed_rows.append(
                    {
                        "date": raw_date,
                        "open": float(o),
                        "high": float(h),
                        "low": float(l),
                        "close": float(c),
                        "volume": int(v),
                    }
                )

    latest_date = parsed_rows[-1]["date"] if parsed_rows else None
    if expected_as_of is not None and latest_date is not None:
        if latest_date > expected_as_of:
            errors.append(
                f"snapshot contains future bar {latest_date} beyond expected as_of {expected_as_of}"
            )
        elif latest_date < expected_as_of:
            errors.append(
                f"snapshot latest bar {latest_date} precedes expected as_of {expected_as_of}"
            )

    if errors:
        return ValidationResult(
            valid=False,
            errors=errors[:25],
            row_count=len(bars),
            latest_date=latest_date,
            data_sha256=data_hash,
            dataframe=None,
        )

    df = pd.DataFrame(parsed_rows, columns=list(REQUIRED_COLUMNS))
    return ValidationResult(
        valid=True,
        errors=[],
        row_count=len(df),
        latest_date=latest_date,
        data_sha256=data_hash,
        dataframe=df,
    )


def _parse_csv_number(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s.lower() in {"nan", "null", "none"}:
        return None
    val = float(s)
    return val


def _parse_csv_volume(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s.lower() in {"nan", "null", "none"}:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def load_csv_bars(csv_path: Path) -> list[dict[str, Any]]:
    """Load an OHLCV CSV into bar dicts (filtering Name=='NVDA' if present)."""
    bars: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return []
        has_name = "Name" in reader.fieldnames
        for row in reader:
            if has_name and row.get("Name", "").strip() != "NVDA":
                continue
            bar: dict[str, Any] = {}
            for col in REQUIRED_COLUMNS:
                if col not in row:
                    continue
                if col == "date":
                    bar[col] = row[col].strip() if row[col] is not None else None
                elif col == "volume":
                    bar[col] = _parse_csv_volume(row[col])
                else:
                    bar[col] = _parse_csv_number(row[col])
            bars.append(bar)
    return bars


def merge_authoritative_snapshot(
    historical_bars: list[dict[str, Any]],
    snapshot_bars: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge earlier clean history with latest authoritative API snapshot.

    The latest snapshot is authoritative for all dates from its earliest date
    onward (including any repaired bars), while preserving earlier valid history
    before the snapshot window.
    """
    if not snapshot_bars:
        return list(historical_bars)
    earliest_snap_date = min(str(b["date"]) for b in snapshot_bars)
    earlier = [b for b in historical_bars if str(b["date"]) < earliest_snap_date]
    merged_by_date: dict[str, dict[str, Any]] = {str(b["date"]): dict(b) for b in earlier}
    for b in snapshot_bars:
        merged_by_date[str(b["date"])] = dict(b)
    return [merged_by_date[d] for d in sorted(merged_by_date.keys())]
