#!/usr/bin/env python3
"""
Build cancel order updates from preprocessed data.

Default layout:
  input : ./data/processed/prep__<SYMBOL>__*.parquet
  output: ./data/processed/cancel__<SYMBOL>_orders.parquet
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time

import pandas as pd


ORDER_FILE = "order_updates.parquet"
TRADE_FILE = "trade_updates.parquet"
CANCEL_SIGNAL_FILE = "signals_arb_cancel.parquet"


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


def infer_ttype(row) -> str:
    is_maker = row.get("is_maker")
    if pd.notna(is_maker):
        return "maker" if bool(is_maker) else "taker"

    tif = row.get("time_in_force")
    if isinstance(tif, str):
        tif_u = tif.upper()
        if tif_u in {"IOC", "FOK"}:
            return "taker"
        if tif_u in {"GTX", "PO", "POST_ONLY"}:
            return "maker"

    otype = row.get("order_type")
    if isinstance(otype, str) and "MARKET" in otype.upper():
        return "taker"

    return pd.NA


def latest_cancel_signals(df_cancel: pd.DataFrame) -> pd.DataFrame:
    if df_cancel.empty or "strategy_id" not in df_cancel.columns:
        return pd.DataFrame(
            columns=[
                "strategy_id",
                "trigger_ts",
                "opening_bid0",
                "opening_ask0",
                "hedging_bid0",
                "hedging_ask0",
            ]
        )

    cols = [
        "strategy_id",
        "trigger_ts",
        "opening_bid0",
        "opening_ask0",
        "hedging_bid0",
        "hedging_ask0",
    ]
    present = [c for c in cols if c in df_cancel.columns]
    df_cancel = df_cancel[present].copy()

    if "trigger_ts" in df_cancel.columns:
        df_cancel = df_cancel.sort_values(["strategy_id", "trigger_ts"])
        df_cancel = df_cancel.drop_duplicates("strategy_id", keep="last")
    else:
        df_cancel = df_cancel.drop_duplicates("strategy_id", keep="last")
        df_cancel["trigger_ts"] = pd.NA

    return df_cancel


def prep_path(input_dir: str, symbol: str, filename: str) -> str:
    return os.path.join(input_dir, f"prep__{symbol}__{filename}")


def build_cancel_orders(symbol: str, input_dir: str, output_dir: str) -> None:
    symbol_key = symbol.upper()
    order_path = prep_path(input_dir, symbol, ORDER_FILE)
    trade_path = prep_path(input_dir, symbol, TRADE_FILE)
    cancel_sig_path = prep_path(input_dir, symbol, CANCEL_SIGNAL_FILE)

    if not os.path.exists(order_path):
        print(f"Skip {symbol_key}: missing {ORDER_FILE}")
        return

    order_cols = [
        "order_id",
        "client_order_id",
        "event_time",
        "status",
        "trading_venue",
        "side",
        "price",
        "quantity",
        "cumulative_filled_quantity",
        "time_in_force",
        "order_type",
        "symbol",
        "strategy_id",
        "ts_us",
    ]
    df_order = pd.read_parquet(order_path)
    missing = [c for c in order_cols if c not in df_order.columns]
    if missing:
        for col in missing:
            df_order[col] = pd.NA
    df_order = df_order[order_cols].copy()

    if os.path.exists(trade_path):
        trade_cols = ["order_id", "event_time", "is_maker"]
        df_trade = pd.read_parquet(trade_path)
        missing = [c for c in trade_cols if c not in df_trade.columns]
        if missing:
            for col in missing:
                df_trade[col] = pd.NA
        df_trade = df_trade[trade_cols].copy()
    else:
        df_trade = pd.DataFrame(columns=["order_id", "event_time", "is_maker"])

    if os.path.exists(cancel_sig_path):
        df_cancel = pd.read_parquet(cancel_sig_path)
    else:
        df_cancel = pd.DataFrame()

    if df_order.empty:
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
        out_path = os.path.join(output_dir, f"cancel__{symbol_key}_orders.parquet")
        empty_out.to_parquet(out_path, index=False)
        print(f"{symbol_key}: 0 cancel orders")
        return

    if df_order["strategy_id"].isna().any():
        df_order["strategy_id"] = df_order["client_order_id"].apply(extract_strategy_id)

    df_order["status"] = df_order["status"].astype(str).str.strip().str.lower()
    df_cancel_orders = df_order[df_order["status"].isin(["canceled", "cancelled", "cancel"])].copy()

    if df_cancel_orders.empty:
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
        out_path = os.path.join(output_dir, f"cancel__{symbol_key}_orders.parquet")
        empty_out.to_parquet(out_path, index=False)
        print(f"{symbol_key}: 0 cancel orders")
        return

    df_cancel_latest = latest_cancel_signals(df_cancel)
    df_cancel_orders = df_cancel_orders.merge(
        df_cancel_latest, on="strategy_id", how="left"
    )

    # create_ts uses cancel trigger_ts (no fallback)
    df_cancel_orders["create_ts"] = df_cancel_orders.get("trigger_ts", pd.NA)

    df_cancel_orders["update_ts"] = df_cancel_orders["event_time"]
    df_cancel_orders["signal_ts"] = df_cancel_orders["create_ts"]

    df_cancel_orders["amount_filled"] = pd.to_numeric(
        df_cancel_orders["cumulative_filled_quantity"], errors="coerce"
    )

    if df_trade.empty or df_trade["order_id"].isna().all():
        df_cancel_orders["is_maker"] = pd.NA
    else:
        df_trade_sorted = df_trade.sort_values(["order_id", "event_time"])
        last_trade = df_trade_sorted.groupby("order_id", sort=False).tail(1)
        trade_is_maker = (
            last_trade.set_index("order_id")["is_maker"] if len(last_trade) > 0 else {}
        )
        df_cancel_orders["is_maker"] = df_cancel_orders["order_id"].map(trade_is_maker)
    df_cancel_orders["ttype"] = df_cancel_orders.apply(infer_ttype, axis=1)

    if "symbol" in df_cancel_orders.columns:
        df_cancel_orders["symbol"] = df_cancel_orders["symbol"].map(normalize_symbol)
    if "side" in df_cancel_orders.columns:
        df_cancel_orders["side"] = df_cancel_orders["side"].astype(str).str.lower()

    df_cancel_orders["client_order_id"] = pd.to_numeric(
        df_cancel_orders["client_order_id"], errors="coerce"
    ).astype("Int64")
    df_cancel_orders["signal_ts"] = pd.to_numeric(
        df_cancel_orders["signal_ts"], errors="coerce"
    ).astype("Int64")
    df_cancel_orders["create_ts"] = pd.to_numeric(
        df_cancel_orders["create_ts"], errors="coerce"
    ).astype("Int64")
    df_cancel_orders["update_ts"] = pd.to_numeric(
        df_cancel_orders["update_ts"], errors="coerce"
    ).astype("Int64")

    df_cancel_orders["inpos"] = pd.NA
    df_cancel_orders["tlen"] = pd.NA
    df_cancel_orders["from_key"] = df_cancel_orders["strategy_id"]
    df_cancel_orders["price_offset"] = pd.NA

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
        "quantity",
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
        if col not in df_cancel_orders.columns:
            df_cancel_orders[col] = pd.NA
    df_out = df_cancel_orders[output_cols].copy()
    df_out.rename(
        columns={
            "trading_venue": "venue",
            "quantity": "amount_init",
        },
        inplace=True,
    )

    out_path = os.path.join(output_dir, f"cancel__{symbol_key}_orders.parquet")
    df_out.to_parquet(out_path, index=False)
    print(f"{symbol_key}: {len(df_out)} cancel orders")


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
    parser = argparse.ArgumentParser(description="Build cancel orders (step 1)")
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
            build_cancel_orders(symbol, input_dir, output_dir)
    else:
        print(f"Using {max_workers} workers for {len(symbols)} symbols")
        errors = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(build_cancel_orders, symbol, input_dir, output_dir): symbol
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
