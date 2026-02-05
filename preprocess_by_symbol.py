#!/usr/bin/env python3
"""
Step 2: preprocess per-symbol parquet files.

Default layout:
  input : ./data/processed/split__<SYMBOL>__*.parquet
  output: ./data/processed/prep__<SYMBOL>__*.parquet
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time

import pandas as pd


TS_US_THRESHOLD = 100_000_000_000_000  # 1e14
TS_MS_THRESHOLD = 100_000_000_000      # 1e11
TS_S_THRESHOLD = 1_000_000_000         # 1e9

OKX_MULTIPLIER_CACHE = os.path.join(
    os.path.dirname(__file__),
    "okx_swap_multipliers.json",
)

SIGNAL_SYMBOL_COLS = ("opening_symbol", "hedging_symbol")
PARQUET_FILES = (
    "order_updates.parquet",
    "trade_updates.parquet",
    "signals_arb_open.parquet",
    "signals_arb_hedge.parquet",
    "signals_arb_cancel.parquet",
    "signals_arb_close.parquet",
)
SIGNAL_TS_COLS = {
    "signals_arb_open.parquet": ("create_ts",),
    "signals_arb_hedge.parquet": ("market_ts",),
    "signals_arb_cancel.parquet": ("create_ts",),
    "signals_arb_close.parquet": ("create_ts",),
}


def normalize_symbol(value) -> str:
    if value is None or pd.isna(value):
        return ""
    s = str(value).upper()
    if s == "NAN":
        return ""
    s = s.replace("-", "").replace("_", "")
    for suffix in ("SWAP", "PERP"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def extract_strategy_id(client_order_id):
    if client_order_id is None or pd.isna(client_order_id):
        return pd.NA
    try:
        val = int(client_order_id)
    except (TypeError, ValueError):
        return pd.NA
    return (val >> 32) & 0xFFFFFFFF


def parse_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_okx_multiplier_cache(cache_path: str) -> dict[str, float] | None:
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: failed to read OKX multiplier cache: {cache_path} ({exc})")
        return None
    if not isinstance(payload, dict):
        return None
    mapping = payload.get("multipliers", payload)
    if not isinstance(mapping, dict):
        return None
    multipliers: dict[str, float] = {}
    for key, value in mapping.items():
        symbol_key = normalize_symbol(key)
        if not symbol_key:
            continue
        mult = parse_float(value)
        if mult is None:
            continue
        multipliers[symbol_key] = mult
    return multipliers or None


def apply_okx_contract_multipliers(
    df: pd.DataFrame, multipliers: dict[str, float], qty_cols: list[str]
) -> None:
    if df.empty or not multipliers:
        return
    if "trading_venue" not in df.columns or "symbol" not in df.columns:
        return
    okx_mask = df["trading_venue"].astype(str) == "OkexFutures"
    if not okx_mask.any():
        return
    symbol_keys = df.loc[okx_mask, "symbol"].map(normalize_symbol)
    mults = symbol_keys.map(lambda k: multipliers.get(k, pd.NA))
    mults = mults.fillna(1.0)
    for col in qty_cols:
        if col in df.columns:
            df.loc[okx_mask, col] = df.loc[okx_mask, col] * mults


def normalize_ts_us(value):
    if value is None or pd.isna(value):
        return pd.NA
    try:
        ts = int(value)
    except (TypeError, ValueError):
        return pd.NA
    if ts <= 0:
        return ts
    if ts >= TS_US_THRESHOLD:
        return ts
    if ts >= TS_MS_THRESHOLD:
        return ts * 1000
    if ts >= TS_S_THRESHOLD:
        return ts * 1_000_000
    return ts


def normalize_ts_col(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        return
    df[col] = df[col].map(normalize_ts_us).astype("Int64")


def normalize_symbol_cols(df: pd.DataFrame, cols: tuple[str, ...]) -> None:
    for col in cols:
        if col in df.columns:
            df[col] = df[col].map(normalize_symbol)


def parse_split_name(filename: str) -> tuple[str, str] | None:
    if not filename.startswith("split__"):
        return None
    parts = filename.split("__", 2)
    if len(parts) != 3:
        return None
    return parts[1], parts[2]


def preprocess_file(
    path: str, output_dir: str, okx_multipliers: dict[str, float]
) -> None:
    name = os.path.basename(path)
    parsed = parse_split_name(name)
    if not parsed:
        return
    symbol, filename = parsed
    if symbol == "MISSING":
        return

    df = pd.read_parquet(path)
    if df.empty:
        out_path = os.path.join(output_dir, f"prep__{symbol}__{filename}")
        df.to_parquet(out_path, index=False)
        return

    if filename in ("order_updates.parquet", "trade_updates.parquet"):
        normalize_ts_col(df, "event_time")
        normalize_symbol_cols(df, ("symbol",))
        if "client_order_id" in df.columns:
            df["strategy_id"] = df["client_order_id"].apply(extract_strategy_id)
        apply_okx_contract_multipliers(
            df,
            okx_multipliers,
            ["quantity", "last_executed_qty", "cumulative_filled_quantity"],
        )
    else:
        normalize_symbol_cols(df, SIGNAL_SYMBOL_COLS)
        ts_cols = SIGNAL_TS_COLS.get(filename, ())
        for col in ts_cols:
            normalize_ts_col(df, col)

    out_path = os.path.join(output_dir, f"prep__{symbol}__{filename}")
    df.to_parquet(out_path, index=False)


def collect_split_files(input_dir: str, include_missing: bool) -> list[str]:
    files = []
    for name in os.listdir(input_dir):
        if not name.startswith("split__") or not name.endswith(".parquet"):
            continue
        parsed = parse_split_name(name)
        if not parsed:
            continue
        symbol, _ = parsed
        if symbol == "MISSING" and not include_missing:
            continue
        files.append(os.path.join(input_dir, name))
    return sorted(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess parquet files by symbol")
    parser.add_argument(
        "--input-dir",
        default=os.path.join(os.getcwd(), "data", "processed"),
        help="Input directory (default: ./data/processed)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.getcwd(), "data", "processed"),
        help="Output directory (default: ./data/processed)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes (0 = auto)",
    )
    parser.add_argument(
        "--include-missing",
        action="store_true",
        help="Include __missing directory if present",
    )
    args = parser.parse_args()

    input_dir = os.path.expanduser(args.input_dir)
    output_dir = os.path.expanduser(args.output_dir)
    if not os.path.isdir(input_dir):
        raise SystemExit(f"Input dir not found: {input_dir}")

    split_files = collect_split_files(input_dir, args.include_missing)
    if not split_files:
        raise SystemExit(f"No split files found: {input_dir}")

    okx_multipliers = read_okx_multiplier_cache(OKX_MULTIPLIER_CACHE) or {}
    if okx_multipliers:
        print(f"Using OKX cache: {OKX_MULTIPLIER_CACHE} ({len(okx_multipliers)} symbols)")
    else:
        print("OKX multiplier cache missing or empty; skip multiplier adjustment")

    if args.workers and args.workers > 0:
        max_workers = min(args.workers, len(split_files))
    else:
        max_workers = min(len(split_files), os.cpu_count() or 1)

    os.makedirs(output_dir, exist_ok=True)
    start_ts = time.monotonic()

    if max_workers <= 1 or len(split_files) == 1:
        max_workers = 1
        print(f"Using {max_workers} worker for {len(split_files)} files")
        for path in split_files:
            preprocess_file(path, output_dir, okx_multipliers)
    else:
        print(f"Using {max_workers} workers for {len(split_files)} files")
        errors = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(preprocess_file, path, output_dir, okx_multipliers): path
                for path in split_files
            }
            for future in concurrent.futures.as_completed(future_map):
                path = future_map[future]
                try:
                    future.result()
                except Exception as exc:
                    errors.append((path, exc))
        if errors:
            for path, exc in errors:
                print(f"Error: {os.path.basename(path)} failed: {exc}")
            raise SystemExit(f"{len(errors)} file(s) failed")

    elapsed = time.monotonic() - start_ts
    print(f"Done. Output directory: {output_dir} (elapsed {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
