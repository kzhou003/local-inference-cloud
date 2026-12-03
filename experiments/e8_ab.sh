#!/usr/bin/env bash
# E8 step 3: promote, then the same mixed trace (same seeds) under each policy.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${V:-b0001}; DUR=${DUR:-150}
bin/lic ev promote --version "$V" | grep -v state=
ART=$(curl -s "${LIC_URL:-http://127.0.0.1:8080}/admin/state" | python3 -c 'import sys,json; print(json.load(sys.stdin)["learned"]["production"])')
echo "router production bandit: $ART"
for arm in rr cost learned; do
  case $arm in
    rr) bin/lic set '{"policy":"rr","reset_index":true}' >/dev/null ;;
    cost) bin/lic set '{"policy":"cost","profile":"LOAD_BALANCED","reset_index":true}' >/dev/null ;;
    learned) bin/lic set '{"policy":"learned","reset_index":true}' >/dev/null ;;
  esac
  bin/lic load PD --rate 4 --duration "$DUR" --seed 71 --out results/e8.jsonl --tag "e8ab-$arm-pd" --quiet 2>/dev/null &
  bin/lic load HOTMIX --rate 10 --duration "$DUR" --seed 72 --out results/e8.jsonl --tag "e8ab-$arm-hot" --quiet 2>/dev/null &
  wait; sleep 5
done
for arm in rr cost learned; do for c in pd hot; do
  bin/lic summary results/e8.jsonl --tag "e8ab-$arm-$c" | grep -E "==|goodput|ttft|tpot|engine"; done; done
