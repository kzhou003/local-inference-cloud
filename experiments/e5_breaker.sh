#!/usr/bin/env bash
# E5 (lab C1): the engine process dies inside a pod (SIGKILL to EngineCore). The pod stays Ready
# until its probes fail, so Kubernetes keeps routing to it; its API server answers 500.
# MIX at 6 req/s, breaker on (default) vs off. (A force-deleted pod is NOT a good fault for this:
# the kubelet still drains it and the EndpointSlice removes it before anything fails.)
set -euo pipefail
cd "$(dirname "$0")/.."
for mode in on off; do
  if [ $mode = on ]; then B='{"base_s":2.0,"max_s":60.0,"scrape_fail_eject":3}'; else B='{"base_s":0.0,"max_s":0.0,"scrape_fail_eject":1000000}'; fi
  kubectl -n lic rollout status deploy/vllm-interactive --timeout=600s >/dev/null
  until [ "$(curl -s localhost:8080/admin/state | python3 -c 'import sys,json; print(sum(1 for w in json.load(sys.stdin)["workers"]))')" = 2 ]; do sleep 3; done
  bin/lic set "{\"policy\":\"least\",\"breaker\":$B,\"reset_index\":true}" >/dev/null
  bin/lic load MIX --rate 6 --duration 60 --seed 52 --out results/e5.jsonl --tag "e5k-$mode" --quiet 2>/dev/null &
  sleep 20
  victim=$(kubectl -n lic get pod -l app=vllm,track=stable -o jsonpath='{.items[0].metadata.name}')
  echo "$(date +%T) SIGKILL EngineCore in $victim (breaker $mode)"
  kubectl -n lic exec "$victim" -- sh -c 'kill -9 $(pgrep -f EngineCore)' || true
  wait
  sleep 5
  curl -s localhost:8080/admin/state | python3 -c 'import sys,json; [print("  ", w["id"], "fail_streak", w["fail_streak"], "cooling", w["cooling_down"]) for w in json.load(sys.stdin)["workers"]]'
done
bin/lic set '{"breaker":{"base_s":2.0,"max_s":60.0,"scrape_fail_eject":3}}' >/dev/null
for mode in on off; do bin/lic summary results/e5.jsonl --tag "e5k-$mode" | grep -E "==|goodput|ttft"; done
p=$(kubectl -n lic get pod -l app=lic-router -o jsonpath='{.items[0].metadata.name}')
kubectl -n lic logs "$p" --since=10m | grep -cE "eject .*http_500|eject .*scrape" || true
