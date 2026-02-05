#!/usr/bin/env bash
set -euo pipefail

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

run_step() {
  local name="$1"
  shift
  log "START ${name}"
  local start_ts end_ts
  start_ts=$(date +%s)
  "$@"
  end_ts=$(date +%s)
  log "END ${name} (elapsed $((end_ts - start_ts))s)"
}

log "PIPELINE START"
pipeline_start=$(date +%s)

log "CLEANUP old derived data"
rm -rf \
  data/by_symbol \
  data/by_symbol_preprocessed \
  data/step1_open_orders \
  data/step1_hedge_orders \
  data/step1_trade_open_orders \
  data/step1_trade_hedge_orders \
  data/step1_cancel_orders \
  data/step1_orders_merged \
  data/processed \
  data/orders_final

run_step "split_parquet_by_symbol" python3 split_parquet_by_symbol.py
run_step "preprocess_by_symbol" python3 preprocess_by_symbol.py

names=()
pids=()

run_step "build_open_orders" python3 build_open_orders.py &
pids+=("$!")
names+=("build_open_orders")

run_step "build_hedge_orders" python3 build_hedge_orders.py &
pids+=("$!")
names+=("build_hedge_orders")

run_step "build_cancel_orders" python3 build_cancel_orders.py &
pids+=("$!")
names+=("build_cancel_orders")

run_step "build_trade_open_orders" python3 build_trade_orders_open.py &
pids+=("$!")
names+=("build_trade_open_orders")

run_step "build_trade_hedge_orders" python3 build_trade_orders_hedge.py &
pids+=("$!")
names+=("build_trade_hedge_orders")

for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    log "FAILED ${names[$i]}"
    exit 1
  fi
done

run_step "merge_orders" python3 merge_orders.py

log "CLEANUP intermediate outputs"
rm -rf data/processed

run_step "show_status_counts_SOLUSDT" python3 show_status_counts.py --symbol SOLUSDT --stage orders_final --file SOLUSDT_orders.parquet

pipeline_end=$(date +%s)
log "PIPELINE END (elapsed $((pipeline_end - pipeline_start))s)"
