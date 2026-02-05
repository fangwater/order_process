#!/usr/bin/env python3
"""
Split parquet files by symbol into per-symbol outputs.

Default layout:
  input : ./data/*.parquet
  output: ./data/processed/split__<SYMBOL>__<source_file>.parquet
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time

import pandas as pd


SIGNAL_SYMBOL_COLS = ("opening_symbol", "hedging_symbol")
FILE_SYMBOL_COLS = {
    "order_updates.parquet": ("symbol",),
    "trade_updates.parquet": ("symbol",),
    "signals_arb_open.parquet": SIGNAL_SYMBOL_COLS,
    "signals_arb_hedge.parquet": SIGNAL_SYMBOL_COLS,
    "signals_arb_cancel.parquet": SIGNAL_SYMBOL_COLS,
    "signals_arb_close.parquet": SIGNAL_SYMBOL_COLS,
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


def resolve_symbol_cols(filename: str, df: pd.DataFrame) -> list[str]:
    cols = FILE_SYMBOL_COLS.get(filename)
    if cols:
        present = [c for c in cols if c in df.columns]
        if present:
            return present
    if any(col in df.columns for col in SIGNAL_SYMBOL_COLS):
        return [c for c in SIGNAL_SYMBOL_COLS if c in df.columns]
    if "symbol" in df.columns:
        return ["symbol"]
    return []


def split_one_file(path: str, output_dir: str) -> None:
    filename = os.path.basename(path)
    df = pd.read_parquet(path)
    if df.empty:
        print(f"Skip empty file: {filename}")
        return

    symbol_cols = resolve_symbol_cols(filename, df)
    if not symbol_cols:
        print(f"Warning: no symbol columns found: {filename}")
        return

    normalized = {col: df[col].map(normalize_symbol) for col in symbol_cols}
    symbol_keys: set[str] = set()
    for series in normalized.values():
        symbol_keys.update(series.dropna().unique().tolist())
    symbol_keys.discard("")

    if not symbol_keys:
        print(f"Warning: no symbols detected: {filename}")
    else:
        print(f"{filename}: {len(symbol_keys)} symbols")

    missing_mask = None
    for series in normalized.values():
        empty = (series == "") | series.isna()
        missing_mask = empty if missing_mask is None else (missing_mask & empty)

    for symbol in sorted(symbol_keys):
        mask = None
        for series in normalized.values():
            match = series == symbol
            mask = match if mask is None else (mask | match)
        if mask is None or not mask.any():
            continue
        out_path = os.path.join(output_dir, f"split__{symbol}__{filename}")
        df.loc[mask].to_parquet(out_path, index=False)

    if missing_mask is not None and missing_mask.any():
        missing_path = os.path.join(output_dir, f"split__MISSING__{filename}")
        df.loc[missing_mask].to_parquet(missing_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split parquet files by symbol")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(os.getcwd(), "data"),
        help="Directory containing parquet files (default: ./data)",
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
    args = parser.parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir

    if not os.path.isdir(data_dir):
        raise SystemExit(f"Data dir not found: {data_dir}")

    parquet_files = [
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.endswith(".parquet")
    ]
    if not parquet_files:
        raise SystemExit(f"No parquet files found: {data_dir}")

    os.makedirs(output_dir, exist_ok=True)
    parquet_files = sorted(parquet_files)
    if args.workers and args.workers > 0:
        max_workers = min(args.workers, len(parquet_files))
    else:
        max_workers = min(len(parquet_files), os.cpu_count() or 1)

    if max_workers <= 1 or len(parquet_files) == 1:
        max_workers = 1
        print(f"Using {max_workers} worker for {len(parquet_files)} files")
        start_ts = time.monotonic()
        for path in parquet_files:
            split_one_file(path, output_dir)
    else:
        print(f"Using {max_workers} workers for {len(parquet_files)} files")
        start_ts = time.monotonic()
        errors = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(split_one_file, path, output_dir): path
                for path in parquet_files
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
