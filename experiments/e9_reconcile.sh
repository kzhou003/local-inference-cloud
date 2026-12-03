#!/usr/bin/env bash
# E9 (lab 07): change event -> plan -> validate -> reconcile, twice:
#   1) the planner's own plan from discovery + validated artifacts (router patch, maybe an engine change)
#   2) an operator change request with a bad engine flag (--enforce-eager): canary -> gate -> ROLLED_BACK
set -euo pipefail
cd "$(dirname "$0")/.."
bin/lic set '{"policy":"cost","profile":"LOAD_BALANCED"}' >/dev/null
bin/lic ev discover | grep -v state=
bin/lic ev analyze --tags e7-train,e7r12-off,e7r12-p50,e7r12-p90 | grep -v state=
out=$(bin/lic ev plan | grep -v state=); echo "$out"
v=$(echo "$out" | grep -o 'plan ds-[0-9a-f]*' | head -1 | cut -d' ' -f2)
if [ -n "$v" ]; then bin/lic ev reconcile --version "$v" --watch-s 30 | grep -v state=; fi
bin/lic load MIX --rate 6 --duration 40 --seed 99 --out results/e9.jsonl --tag e9-after-plan --quiet 2>/dev/null &
out=$(bin/lic ev plan --override '{"engine":{"enforce-eager":true}}' | grep -v state=); echo "$out"
v=$(echo "$out" | grep -o 'plan ds-[0-9a-f]*' | head -1 | cut -d' ' -f2)
wait
bin/lic ev reconcile --version "$v" --bench-n 120 | grep -v state=
bin/lic ev ledger --kind plan | grep -v state=
