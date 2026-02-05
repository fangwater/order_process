#!/usr/bin/env python3
"""
Show head rows of a parquet file.

Examples:
  python3 show_head.py --path data/orders_final/BTCUSDT_orders.parquet
  python3 show_head.py --symbol BTCUSDT --rows 10
"""

from __future__ import annotations

import argparse
import os

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Show head rows of a parquet file")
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
    parser.add_argument("--rows", type=int, default=5, help="Number of rows to show")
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

    df = pd.read_parquet(path)
    if df.empty:
        print("Empty dataframe")
        return
    print(df.head(args.rows).to_string(index=False))


if __name__ == "__main__":
    main()
