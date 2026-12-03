#!/usr/bin/env bash
# E8 step 1: exploration logging. policy=learned with no production artifact = uniform over the
# 4 arms, propensity 1/4 logged per decision. Two traffic classes run concurrently so contexts
# differ per request: PD (prefill/decode interference) and HOTMIX (8 hot 2K-token prefixes).
set -euo pipefail
cd "$(dirname "$0")/.."
DUR=${DUR:-240}; TAG=${TAG:-e8x}; SEED=${SEED:-41}
bin/lic set '{"policy":"learned","learned":{"mode":"off","production":null,"candidate":null},"reset_index":true}' >/dev/null
bin/lic load PD --rate 4 --duration "$DUR" --seed "$SEED" --out results/e8.jsonl --tag "$TAG-pd" --quiet 2>/dev/null &
bin/lic load HOTMIX --rate 10 --duration "$DUR" --seed "$((SEED+1))" --out results/e8.jsonl --tag "$TAG-hot" --quiet 2>/dev/null &
wait
bin/lic summary results/e8.jsonl --tag "$TAG-pd" | grep -E "==|goodput|ttft|tpot"
bin/lic summary results/e8.jsonl --tag "$TAG-hot" | grep -E "==|goodput|ttft|tpot|engine"
