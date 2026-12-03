#!/usr/bin/env bash
# E8 step 2: shadow -> canary -> promote/rollback for bandit $V, then a same-seed A/B.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${V:-b0001}; DUR=${DUR:-150}
mixed() {  # tag seed duration
  bin/lic load PD --rate 4 --duration "$3" --seed "$2" --out results/e8.jsonl --tag "$1-pd" --quiet 2>/dev/null &
  bin/lic load HOTMIX --rate 10 --duration "$3" --seed "$(($2+1))" --out results/e8.jsonl --tag "$1-hot" --quiet 2>/dev/null &
  wait
}
echo "## production = cost/LOAD_BALANCED; $V in shadow"
bin/lic set '{"policy":"cost","profile":"LOAD_BALANCED","learned":{"mode":"off","production":null,"candidate":null},"reset_index":true}' >/dev/null
bin/lic ev shadow --version "$V" | grep -v state=
mixed e8s 51 90
bin/lic ev shadow-report --version "$V" --tags e8s-pd,e8s-hot | grep -v state=
echo "## canary 30%"
bin/lic ev canary --version "$V" --fraction 0.3 | grep -v state=
mixed e8c 61 "$DUR"
bin/lic ev canary-report --version "$V" --tags e8c-pd,e8c-hot | grep -v state=
