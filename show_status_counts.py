#!/usr/bin/env python3
"""
Show status counts for a parquet file.

Examples:
  python3 show_status_counts.py --path data/orders_final/SOLUSDT_orders.parquet
  python3 show_status_counts.py --symbol SOLUSDT
"""

from __future__ import annotations

import argparse
import os

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Show status counts")
    parser.add_argument("--path", help="Parquet file path")
    parser.add_argument(
        "--symbol",
        help="Symbol name (used with --stage when --path is not provided)",
    )
    parser.add_argument(
        "--stage",
        default="orders_final",
        help="Stage directory under ./data (default: orders_final)",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Override file name (default: <SYMBOL>_orders.parquet)",
    )
    args = parser.parse_args()

    if args.path:
        path = os.path.expanduser(args.path)
    else:
        if not args.symbol:
            raise SystemExit("Provide --path or --symbol")
        symbol = args.symbol.upper()
        filename = args.file or f"{symbol}_orders.parquet"
        path = os.path.join(os.getcwd(), "data", args.stage, filename)

    if not os.path.exists(path):
        raise SystemExit(f"File not found: {path}")

    df = pd.read_parquet(path, columns=["status"])
    if df.empty:
        print("Empty dataframe")
        return
    status = df["status"].astype(str).str.strip().str.lower()
    counts = status.value_counts()
    print(counts.to_string())


if __name__ == "__main__":
    main()
