#!/usr/bin/env python3
"""
Build hedge-order records from preprocessed data.

Default layout:
  input : ./data/processed/prep__<SYMBOL>__*.parquet
  output: ./data/processed/hedge__<SYMBOL>_orders.parquet
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time

import pandas as pd


ORDER_FILE = "order_updates.parquet"
TRADE_FILE = "trade_updates.parquet"
HEDGE_SIGNAL_FILE = "signals_arb_hedge.parquet"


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


def match_hedge_signals(df_orders: pd.DataFrame, df_sig: pd.DataFrame) -> pd.DataFrame:
    signal_cols = [
        "strategy_id",
        "market_ts",
        "opening_venue",
        "hedging_venue",
        "opening_bid0",
        "opening_ask0",
        "hedging_bid0",
        "hedging_ask0",
        "price_offset",
    ]
    for col in signal_cols:
        if col not in df_sig.columns:
            df_sig[col] = pd.NA

    sig = df_sig[signal_cols].copy()
    sig["market_ts"] = pd.to_numeric(sig["market_ts"], errors="coerce")
    sig["strategy_id"] = pd.to_numeric(sig["strategy_id"], errors="coerce")

    orders = df_orders.copy()
    orders["create_ts"] = pd.to_numeric(orders["create_ts"], errors="coerce")
    orders["strategy_id"] = pd.to_numeric(orders["strategy_id"], errors="coerce")
    orders["_row_id"] = range(len(orders))

    valid_orders = orders.dropna(subset=["strategy_id", "create_ts"]).copy()
    valid_sig = sig.dropna(subset=["strategy_id", "market_ts"]).copy()

    if valid_orders.empty or valid_sig.empty:
        orders["signal_ts"] = pd.NA
        for col in signal_cols[2:]:
            if col not in orders.columns:
                orders[col] = pd.NA
        return orders.drop(columns=["_row_id"])

    valid_orders["strategy_id"] = valid_orders["strategy_id"].astype("int64")
    valid_orders["create_ts"] = valid_orders["create_ts"].astype("int64")
    valid_sig["strategy_id"] = valid_sig["strategy_id"].astype("int64")
    valid_sig["market_ts"] = valid_sig["market_ts"].astype("int64")

    merged_cols = [
        "_row_id",
        "signal_ts",
        "opening_venue",
        "hedging_venue",
        "opening_bid0",
        "opening_ask0",
        "hedging_bid0",
        "hedging_ask0",
        "price_offset",
    ]

    sig_groups = {
        sid: group.sort_values("market_ts", kind="mergesort")
        for sid, group in valid_sig.groupby("strategy_id", sort=False)
    }
    merged_parts = []
    for sid, orders_group in valid_orders.groupby("strategy_id", sort=False):
        orders_group = orders_group.sort_values("create_ts", kind="mergesort")
        sig_group = sig_groups.get(sid)
        if sig_group is None or sig_group.empty:
            empty_group = orders_group[["_row_id"]].copy()
            empty_group["signal_ts"] = pd.NA
            for col in merged_cols[2:]:
                empty_group[col] = pd.NA
            merged_parts.append(empty_group)
            continue

        merged_group = pd.merge_asof(
            orders_group,
            sig_group,
            left_on="create_ts",
            right_on="market_ts",
            direction="backward",
            allow_exact_matches=True,
        )
        merged_group = merged_group[
            [
                "_row_id",
                "market_ts",
                "opening_venue",
                "hedging_venue",
                "opening_bid0",
                "opening_ask0",
                "hedging_bid0",
                "hedging_ask0",
                "price_offset",
            ]
        ].rename(columns={"market_ts": "signal_ts"})
        merged_parts.append(merged_group)

    merged = (
        pd.concat(merged_parts, ignore_index=True)
        if merged_parts
        else pd.DataFrame(columns=merged_cols)
    )

    orders = orders.merge(merged, on="_row_id", how="left")
    return orders.drop(columns=["_row_id"])


def prep_path(input_dir: str, symbol: str, filename: str) -> str:
    return os.path.join(input_dir, f"prep__{symbol}__{filename}")


def build_hedge_orders(symbol: str, input_dir: str, output_dir: str) -> None:
    symbol_key = symbol.upper()
    order_path = prep_path(input_dir, symbol, ORDER_FILE)
    if not os.path.exists(order_path):
        print(f"Skip {symbol_key}: missing {ORDER_FILE}")
        return

    trade_path = prep_path(input_dir, symbol, TRADE_FILE)
    hedge_sig_path = prep_path(input_dir, symbol, HEDGE_SIGNAL_FILE)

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

    if os.path.exists(hedge_sig_path):
        df_sig = pd.read_parquet(hedge_sig_path)
    else:
        df_sig = pd.DataFrame()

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
        out_path = os.path.join(output_dir, f"hedge__{symbol_key}_orders.parquet")
        empty_out.to_parquet(out_path, index=False)
        print(f"{symbol_key}: 0 hedge orders")
        return

    if df_order["strategy_id"].isna().any():
        df_order["strategy_id"] = df_order["client_order_id"].apply(extract_strategy_id)

    df_order["create_ts"] = df_order["event_time"]
    if df_order["order_id"].notna().any():
        create_ts_map = df_order.groupby("order_id")["event_time"].min()
        df_order["create_ts"] = df_order["order_id"].map(create_ts_map)
    df_order["update_ts"] = df_order["event_time"]

    df_order["amount_filled"] = pd.to_numeric(
        df_order.get("cumulative_filled_quantity"), errors="coerce"
    )

    df_order["status"] = df_order["status"].astype(str).str.strip().str.lower()
    df_new = df_order[df_order["status"] == "new"].copy()

    if df_new.empty:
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
        out_path = os.path.join(output_dir, f"hedge__{symbol_key}_orders.parquet")
        empty_out.to_parquet(out_path, index=False)
        print(f"{symbol_key}: 0 hedge orders")
        return

    df_new = match_hedge_signals(df_new, df_sig)
    df_new["order_side"] = df_new.apply(classify_order_side, axis=1)
    df_new = df_new[df_new["order_side"] == "hedge"].copy()
    df_new["update_ts"] = df_new["create_ts"]

    if df_trade.empty or df_trade["order_id"].isna().all():
        df_new["is_maker"] = pd.NA
    else:
        df_trade_sorted = df_trade.sort_values(["order_id", "event_time"])
        last_trade = df_trade_sorted.groupby("order_id", sort=False).tail(1)
        trade_is_maker = (
            last_trade.set_index("order_id")["is_maker"] if len(last_trade) > 0 else {}
        )
        df_new["is_maker"] = df_new["order_id"].map(trade_is_maker)
    df_new["ttype"] = df_new.apply(infer_ttype, axis=1)

    if "symbol" in df_new.columns:
        df_new["symbol"] = df_new["symbol"].map(normalize_symbol)

    if "side" in df_new.columns:
        df_new["side"] = df_new["side"].astype(str).str.lower()

    df_new["client_order_id"] = pd.to_numeric(
        df_new["client_order_id"], errors="coerce"
    ).astype("Int64")
    df_new["signal_ts"] = pd.to_numeric(df_new["signal_ts"], errors="coerce").astype(
        "Int64"
    )
    df_new["create_ts"] = pd.to_numeric(df_new["create_ts"], errors="coerce").astype(
        "Int64"
    )
    df_new["update_ts"] = pd.to_numeric(df_new["update_ts"], errors="coerce").astype(
        "Int64"
    )

    df_new["inpos"] = pd.NA
    df_new["tlen"] = pd.NA
    df_new["from_key"] = df_new["strategy_id"]
    if "price_offset" not in df_new.columns:
        df_new["price_offset"] = pd.NA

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
        if col not in df_new.columns:
            df_new[col] = pd.NA
    df_out = df_new[output_cols].copy()
    df_out.rename(
        columns={
            "trading_venue": "venue",
            "quantity": "amount_init",
        },
        inplace=True,
    )

    out_path = os.path.join(output_dir, f"hedge__{symbol_key}_orders.parquet")
    df_out.to_parquet(out_path, index=False)
    print(f"{symbol_key}: {len(df_out)} hedge orders")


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
    parser = argparse.ArgumentParser(description="Build hedge orders table (step 1)")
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
            build_hedge_orders(symbol, input_dir, output_dir)
    else:
        print(f"Using {max_workers} workers for {len(symbols)} symbols")
        errors = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(build_hedge_orders, symbol, input_dir, output_dir): symbol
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
