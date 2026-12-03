#!/usr/bin/env bash
# E3 (lab A4): prefill-heavy (6K in / 16 out) + decode-heavy (128 in / 768 out) on 2 replicas.
# Same arrival trace (same --seed) for every policy. Watch TPOT p99 of the decode-heavy class.
set -euo pipefail
cd "$(dirname "$0")/.."
RATE=${RATE:-6}; DUR=${DUR:-60}
for pol in rr least workload cost; do
  bin/lic set "{\"policy\":\"$pol\",\"profile\":\"LOAD_BALANCED\",\"reset_index\":true}" >/dev/null
  bin/lic load PD --rate "$RATE" --duration "$DUR" --seed 31 --out results/e3.jsonl --tag "e3-$pol" --quiet
  sleep 5
done
for pol in rr least workload cost; do
  bin/lic summary results/e3.jsonl --tag "e3-$pol" --per-worker | grep -E "==|goodput|ttft|tpot|per worker"
  bin/lic summary results/e3.jsonl --tag "e3-$pol" --class short | grep -E "==|tpot"
done
