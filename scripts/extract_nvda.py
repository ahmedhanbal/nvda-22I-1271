"""Extract normalized 6-column NVDA OHLCV snapshots from source CSV."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


REQUIRED_COLS = ["date", "open", "high", "low", "close", "volume"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_nvda(source: Path, output: Path, max_date: str | None = None) -> dict:
    df = pd.read_csv(source)
    if "Name" in df.columns:
        df = df[df["Name"] == "NVDA"].copy()
    df = df[REQUIRED_COLS].copy()
    df["date"] = df["date"].astype(str).str.strip()
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    if max_date:
        df = df[df["date"] <= max_date].copy()
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(int)

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, lineterminator="\n")
    return {
        "rows": int(len(df)),
        "start_date": str(df["date"].iloc[0]),
        "end_date": str(df["date"].iloc[-1]),
        "sha256": sha256_file(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-date", default=None)
    args = parser.parse_args()
    meta = extract_nvda(args.source, args.output, args.max_date)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
