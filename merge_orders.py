#!/usr/bin/env python3
"""
Merge processed outputs into a per-symbol unified table.

Default layout:
  input : ./data/processed/*__<SYMBOL>_orders.parquet
  output: ./data/orders_final/<SYMBOL>_orders.parquet
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time

import pandas as pd


STEP_INPUTS = [
    "open__",
    "hedge__",
    "trade_open__",
    "trade_hedge__",
    "cancel__",
]

OUTPUT_COLS = [
    "symbol",
    "create_ts",
    "update_ts",
    "signal_ts",
    "client_order_id",
    "venue",
    "ttype",
    "side",
    "price",
    "amount_init",
    "amount_filled",
    "status",
    "inpos",
    "tlen",
    "from_key",
    "price_offset",
    "opening_bid0",
    "opening_ask0",
    "hedging_bid0",
    "hedging_ask0",
]


def read_step_file(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for col in OUTPUT_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[OUTPUT_COLS].copy()


def merge_symbol(symbol: str, data_dir: str, output_dir: str) -> None:
    out_symbol = symbol.upper()
    frames = []
    for prefix in STEP_INPUTS:
        path = os.path.join(data_dir, f"{prefix}{symbol}_orders.parquet")
        if os.path.exists(path):
            frames.append(read_step_file(path))

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{out_symbol}_orders.parquet")

    if not frames:
        pd.DataFrame(columns=OUTPUT_COLS).to_parquet(out_path, index=False)
        print(f"{symbol}: 0 rows")
        return

    df_all = pd.concat(frames, ignore_index=True)
    df_all["create_ts"] = pd.to_numeric(df_all["create_ts"], errors="coerce").astype(
        "Int64"
    )
    df_all["update_ts"] = pd.to_numeric(df_all["update_ts"], errors="coerce").astype(
        "Int64"
    )
    df_all.sort_values(
        ["create_ts", "update_ts"], ascending=True, na_position="last", inplace=True
    )
    df_all.to_parquet(out_path, index=False)
    print(f"{out_symbol}: {len(df_all)} rows")


def collect_symbols(data_dir: str) -> list[str]:
    symbols: set[str] = set()
    for name in os.listdir(data_dir):
        if not name.endswith("_orders.parquet"):
            continue
        for prefix in STEP_INPUTS:
            if name.startswith(prefix):
                symbol = name[len(prefix) : -len("_orders.parquet")]
                if symbol:
                    symbols.add(symbol)
                break
    return sorted(symbols)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge processed outputs by symbol")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(os.getcwd(), "data", "processed"),
        help="Data directory containing step outputs (default: ./data/processed)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.getcwd(), "data", "orders_final"),
        help="Output directory (default: ./data/orders_final)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes (0 = auto)",
    )
    args = parser.parse_args()

    data_dir = os.path.expanduser(args.data_dir)
    output_dir = os.path.expanduser(args.output_dir)
    if not os.path.isdir(data_dir):
        raise SystemExit(f"Data dir not found: {data_dir}")

    symbols = collect_symbols(data_dir)
    if not symbols:
        raise SystemExit(f"No symbols found under {data_dir}")

    if args.workers and args.workers > 0:
        max_workers = min(args.workers, len(symbols))
    else:
        max_workers = min(len(symbols), os.cpu_count() or 1)

    os.makedirs(output_dir, exist_ok=True)
    start_ts = time.monotonic()

    if max_workers <= 1 or len(symbols) == 1:
        max_workers = 1
        print(f"Using {max_workers} worker for {len(symbols)} symbols")
        for symbol in symbols:
            merge_symbol(symbol, data_dir, output_dir)
    else:
        print(f"Using {max_workers} workers for {len(symbols)} symbols")
        errors = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(merge_symbol, symbol, data_dir, output_dir): symbol
                for symbol in symbols
            }
            for future in concurrent.futures.as_completed(future_map):
                symbol = future_map[future]
                try:
                    future.result()
                except Exception as exc:
                    errors.append((symbol, exc))
        if errors:
            for symbol, exc in errors:
                print(f"Error: {symbol} failed: {exc}")
            raise SystemExit(f"{len(errors)} symbol(s) failed")

    elapsed = time.monotonic() - start_ts
    print(f"Done. Output directory: {output_dir} (elapsed {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
