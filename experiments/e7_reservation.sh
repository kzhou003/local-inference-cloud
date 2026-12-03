#!/usr/bin/env bash
# E7 (lab D1): KV reservation by quantile of the predicted output length. Same MIX trace at a
# load that makes the engines preempt; routing fixed to "least". Compare off / ceiling / p50 / p90 / p99.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${V:-o0005}; RATE=${RATE:-16}; DUR=${DUR:-90}; CAP=${CAP:-23360}
pod=$(kubectl -n lic get pod -l app=lic-router -o jsonpath='{.items[0].metadata.name}')
TABLE=$(kubectl -n lic exec "$pod" -- cat /data/registry/osl/$V/artifact.json | python3 -c 'import sys,json; print(json.dumps(json.load(sys.stdin)["table"]))')
echo "OSL table $V: $TABLE"
for mode in off ceiling p50 p90 p99; do
  case $mode in
    off) R='{"mode":"off"}' ;;
    ceiling) R="{\"mode\":\"ceiling\",\"capacity_tokens\":{\"interactive\":$CAP}}" ;;
    *) R="{\"mode\":\"quantile\",\"quantile\":\"$mode\",\"table\":$TABLE,\"capacity_tokens\":{\"interactive\":$CAP}}" ;;
  esac
  bin/lic set "{\"policy\":\"least\",\"reservation\":$R,\"reset_index\":true}" >/dev/null
  bin/lic load MIX --rate "$RATE" --duration "$DUR" --seed 97 --out results/e7.jsonl --tag "e7-$mode" --quiet 2>/dev/null
  sleep 5
done
bin/lic set '{"reservation":{"mode":"off"}}' >/dev/null
for mode in off ceiling p50 p90 p99; do
  bin/lic summary results/e7.jsonl --tag "e7-$mode" | grep -E "==|throughput|goodput|ttft|tpot|queue|engine"
done
