#!/usr/bin/env python3
"""
Build trade-derived order updates for hedge-venue orders.

Default layout:
  input : ./data/processed/prep__<SYMBOL>__*.parquet
  output: ./data/processed/trade_hedge__<SYMBOL>_orders.parquet
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time

import pandas as pd


ORDER_FILE = "order_updates.parquet"
TRADE_FILE = "trade_updates.parquet"
OPEN_SIGNAL_FILE = "signals_arb_open.parquet"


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


def classify_order_side(row) -> str:
    if pd.isna(row.get("opening_venue")):
        return pd.NA
    if row.get("trading_venue") == row.get("opening_venue"):
        return "open"
    if row.get("trading_venue") == row.get("hedging_venue"):
        return "hedge"
    return pd.NA


def latest_open_signals(df_open: pd.DataFrame) -> pd.DataFrame:
    if df_open.empty or "strategy_id" not in df_open.columns:
        return pd.DataFrame(columns=["strategy_id", "opening_venue", "hedging_venue"])

    cols = ["strategy_id", "create_ts", "opening_venue", "hedging_venue"]
    present = [c for c in cols if c in df_open.columns]
    df_open = df_open[present].copy()

    if "create_ts" in df_open.columns:
        df_open = df_open.sort_values(["strategy_id", "create_ts"])
        df_open = df_open.drop_duplicates("strategy_id", keep="last")
    else:
        df_open = df_open.drop_duplicates("strategy_id", keep="last")

    return df_open[["strategy_id", "opening_venue", "hedging_venue"]]


def prep_path(input_dir: str, symbol: str, filename: str) -> str:
    return os.path.join(input_dir, f"prep__{symbol}__{filename}")


def build_trade_hedge_orders(symbol: str, input_dir: str, output_dir: str) -> None:
    symbol_key = symbol.upper()
    trade_path = prep_path(input_dir, symbol, TRADE_FILE)
    order_path = prep_path(input_dir, symbol, ORDER_FILE)
    open_sig_path = prep_path(input_dir, symbol, OPEN_SIGNAL_FILE)

    if not os.path.exists(trade_path):
        print(f"Skip {symbol}: missing {TRADE_FILE}")
        return

    trade_cols = [
        "order_id",
        "client_order_id",
        "event_time",
        "trade_time",
        "ts_us",
        "order_status",
        "trading_venue",
        "side",
        "price",
        "quantity",
        "cumulative_filled_quantity",
        "is_maker",
        "symbol",
        "strategy_id",
    ]
    df_trade = pd.read_parquet(trade_path)
    missing = [c for c in trade_cols if c not in df_trade.columns]
    if missing:
        for col in missing:
            df_trade[col] = pd.NA
    df_trade = df_trade[trade_cols].copy()

    if os.path.exists(order_path):
        order_cols = [
            "order_id",
            "client_order_id",
            "event_time",
            "status",
            "trading_venue",
            "quantity",
            "strategy_id",
        ]
        df_order = pd.read_parquet(order_path)
        missing = [c for c in order_cols if c not in df_order.columns]
        if missing:
            for col in missing:
                df_order[col] = pd.NA
        df_order = df_order[order_cols].copy()
    else:
        df_order = pd.DataFrame(
            columns=[
                "order_id",
                "client_order_id",
                "event_time",
                "status",
                "trading_venue",
                "quantity",
                "strategy_id",
            ]
        )

    if os.path.exists(open_sig_path):
        df_open = pd.read_parquet(open_sig_path)
    else:
        df_open = pd.DataFrame()

    if df_trade.empty:
        empty_out = pd.DataFrame(
            columns=[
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
        )
        out_path = os.path.join(output_dir, f"trade_hedge__{symbol_key}_orders.parquet")
        empty_out.to_parquet(out_path, index=False)
        print(f"{symbol_key}: 0 trade hedge orders")
        return

    if df_trade["strategy_id"].isna().any():
        df_trade["strategy_id"] = df_trade["client_order_id"].apply(extract_strategy_id)

    if df_order["strategy_id"].isna().any():
        df_order["strategy_id"] = df_order["client_order_id"].apply(extract_strategy_id)

    df_venue_map = latest_open_signals(df_open)

    df_new_orders = df_order.copy()
    df_new_orders["status"] = df_new_orders["status"].astype(str).str.strip().str.lower()
    df_new_orders = df_new_orders[df_new_orders["status"] == "new"].copy()
    if not df_new_orders.empty and not df_venue_map.empty:
        df_new_orders = df_new_orders.merge(
            df_venue_map, on="strategy_id", how="left"
        )
        df_new_orders["order_side"] = df_new_orders.apply(classify_order_side, axis=1)
    else:
        df_new_orders["order_side"] = pd.NA

    create_ts_by_order = (
        df_new_orders.groupby("order_id")["event_time"].min()
        if not df_new_orders.empty
        else {}
    )
    hedge_create_ts_by_order = (
        df_new_orders[df_new_orders["order_side"] == "hedge"]
        .groupby("order_id")["event_time"]
        .min()
        if not df_new_orders.empty
        else {}
    )
    hedge_amount_init_by_order = (
        df_new_orders[df_new_orders["order_side"] == "hedge"]
        .groupby("order_id")["quantity"]
        .first()
        if not df_new_orders.empty
        else {}
    )
    qty_map = (
        df_order.groupby("order_id")["quantity"].first()
        if not df_order.empty
        else {}
    )

    if not df_venue_map.empty:
        df_trade = df_trade.merge(df_venue_map, on="strategy_id", how="left")
        df_trade["order_side"] = df_trade.apply(classify_order_side, axis=1)
    else:
        df_trade["order_side"] = pd.NA

    df_trade = df_trade[df_trade["order_side"] == "hedge"].copy()
    if df_trade.empty:
        empty_out = pd.DataFrame(
            columns=[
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
        )
        out_path = os.path.join(output_dir, f"trade_hedge__{symbol_key}_orders.parquet")
        empty_out.to_parquet(out_path, index=False)
        print(f"{symbol_key}: 0 trade hedge orders")
        return

    df_trade["create_ts"] = df_trade["order_id"].map(hedge_create_ts_by_order)
    missing_ct = df_trade["create_ts"].isna()
    if missing_ct.any():
        df_trade.loc[missing_ct, "create_ts"] = df_trade.loc[
            missing_ct, "order_id"
        ].map(create_ts_by_order)

    df_trade["update_ts"] = df_trade["trade_time"]
    df_trade["signal_ts"] = df_trade["ts_us"]
    df_trade["status"] = df_trade["order_status"].astype(str).str.strip().str.lower()
    df_trade["ttype"] = df_trade["is_maker"].map(
        lambda v: pd.NA if pd.isna(v) else ("maker" if bool(v) else "taker")
    )
    df_trade["amount_init"] = df_trade["order_id"].map(hedge_amount_init_by_order)
    missing_ai = df_trade["amount_init"].isna()
    if missing_ai.any():
        df_trade.loc[missing_ai, "amount_init"] = df_trade.loc[
            missing_ai, "order_id"
        ].map(qty_map)
    df_trade["amount_filled"] = df_trade["cumulative_filled_quantity"]
    df_trade["from_key"] = df_trade["strategy_id"]
    df_trade["inpos"] = pd.NA
    df_trade["tlen"] = pd.NA
    df_trade["price_offset"] = pd.NA
    df_trade["opening_bid0"] = pd.NA
    df_trade["opening_ask0"] = pd.NA
    df_trade["hedging_bid0"] = pd.NA
    df_trade["hedging_ask0"] = pd.NA

    if "symbol" in df_trade.columns:
        df_trade["symbol"] = df_trade["symbol"].map(normalize_symbol)
    if "side" in df_trade.columns:
        df_trade["side"] = df_trade["side"].astype(str).str.lower()

    df_trade["client_order_id"] = pd.to_numeric(
        df_trade["client_order_id"], errors="coerce"
    ).astype("Int64")
    df_trade["signal_ts"] = pd.to_numeric(df_trade["signal_ts"], errors="coerce").astype(
        "Int64"
    )
    df_trade["create_ts"] = pd.to_numeric(df_trade["create_ts"], errors="coerce").astype(
        "Int64"
    )
    df_trade["update_ts"] = pd.to_numeric(df_trade["update_ts"], errors="coerce").astype(
        "Int64"
    )

    output_cols = [
        "symbol",
        "create_ts",
        "update_ts",
        "signal_ts",
        "client_order_id",
        "trading_venue",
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
    for col in output_cols:
        if col not in df_trade.columns:
            df_trade[col] = pd.NA
    df_out = df_trade[output_cols].copy()
    df_out.rename(columns={"trading_venue": "venue"}, inplace=True)

    out_path = os.path.join(output_dir, f"trade_hedge__{symbol_key}_orders.parquet")
    df_out.to_parquet(out_path, index=False)
    print(f"{symbol_key}: {len(df_out)} trade hedge orders")


def collect_symbols(input_dir: str) -> list[str]:
    symbols = []
    prefix = "prep__"
    suffix = f"__{ORDER_FILE}"
    for name in os.listdir(input_dir):
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        symbol = name[len(prefix) : -len(suffix)]
        if symbol and symbol != "MISSING":
            symbols.append(symbol)
    return sorted(set(symbols))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build trade-derived orders for hedge venue (step 1)"
    )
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

    symbols = collect_symbols(input_dir)
    if not symbols:
        raise SystemExit(f"No symbols found: {input_dir}")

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
            build_trade_hedge_orders(symbol, input_dir, output_dir)
    else:
        print(f"Using {max_workers} workers for {len(symbols)} symbols")
        errors = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(build_trade_hedge_orders, symbol, input_dir, output_dir): symbol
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
            raise SystemExit(f"{len(errors)} symbols failed")

    elapsed = time.monotonic() - start_ts
    print(f"Done. Output directory: {output_dir} (elapsed {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
