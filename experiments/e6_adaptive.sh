#!/usr/bin/env bash
# E6 (lab C2/C3): regime changes with the adaptive controller paused vs running.
#   0-150 s   HOTMIX 6 req/s throughout (cache-hot traffic)
#   40-80 s   MIX burst at 24 req/s on top (overload), otherwise 3 req/s
set -euo pipefail
cd "$(dirname "$0")/.."
for mode in off on; do
  bin/lic set '{"policy":"cost","profile":"LOAD_BALANCED","admission":{"max_inflight_per_worker":0,"max_queue":0,"queue_timeout_s":30},"reset_index":true}' >/dev/null
  if [ $mode = on ]; then bin/lic controller resume >/dev/null; else bin/lic controller pause >/dev/null; fi
  sleep 30
  echo "$(date +%T) start ($mode)"
  bin/lic load HOTMIX --rate 6 --duration 150 --seed 61 --out results/e6.jsonl --tag "e6-$mode-hot" --quiet 2>/dev/null &
  bin/lic load MIX --rate-schedule 0:3,40:24,80:3 --duration 150 --seed 62 --out results/e6.jsonl --tag "e6-$mode-mix" --quiet 2>/dev/null &
  wait
  bin/lic controller pause >/dev/null
done
for t in e6-off-hot e6-off-mix e6-on-hot e6-on-mix; do bin/lic summary results/e6.jsonl --tag $t | grep -E "==|goodput|ttft|engine"; done
pod=$(kubectl -n lic get pod -l app=lic-controller -o jsonpath='{.items[0].metadata.name}')
kubectl -n lic logs "$pod" | grep regime_change | tail -20
