# local-inference-cloud

A small inference cloud on one RTX 5090 (the `latte` machine), built to practise operating LLM serving
the way a cloud does it: Kubernetes (k3s in Docker via k3d), a private registry, Traefik as the
gateway, a custom OpenAI-compatible router, vLLM worker pools, Prometheus/Grafana, and KEDA.

On top of it sits a **self-evolving control plane**: every routing decision is logged with its
propensity, discovery jobs describe the cloud in a versioned contract, a learning pipeline turns
the logs into gated datasets, trains an output-length predictor, a service-model fit and a
contextual bandit, evaluates them off-policy, and releases them through shadow -> canary ->
promote/rollback. A planner turns discovery + learned artifacts into a versioned desired state,
a validator checks it against safety budgets, and a reconciler applies it (router patches,
engine-flag canaries with a benchmark gate). An adaptive controller switches validated profiles
on regime changes. Every step is in an append-only ledger.

Study guides (Chinese), all numbers measured on this box on 2026-12-03:

- [`docs/local-inference-cloud.html`](docs/local-inference-cloud.html): the cloud itself, scenarios S0-S10
- [`docs/evolution-lab.html`](docs/evolution-lab.html): the evolution lab, scenarios E1-E10

```
           fast path (per request)                       slow loops (seconds .. hours)
client -> Traefik -> lic-router ---------> vLLM pods      lic-controller   regime -> profile/admission (5 s)
                     | hard constraints                   lic-evolve jobs  discover -> plan -> validate -> reconcile
                     | cost model / bandit                                 experience -> dataset gate -> train -> OPE
                     | KV quantile reservation                             -> shadow -> canary -> promote | rollback
                     v
                  /data PVC: experience (decision/outcome/control rows), discovery, datasets, registry + ledger
```

## Layout

```
cluster/        k3d config + k3s node image with the NVIDIA container toolkit
deploy/         gpu (device plugin, time-slicing x4), workers (vLLM pools, canary),
                router, monitoring (Prometheus, Grafana, GPU exporter), autoscale (KEDA)
router/         lic-router: EndpointSlice discovery, admission control, SSE proxy,
                policies rr / least / p2c / session / prefix / cache_load / workload / cost / learned,
                decide.py (hard constraints + choice, shared with the simulator), costmodel.py,
                learned.py (bandit runtime), telemetry.py (experience store writer)
evolve/         control + learning planes: analyzers (model, hardware, traffic, runtime), contract.py,
                data/ (episodes, dataset gate), learn/ (OSL predictor, bandit, OPE, calibration),
                controllers/adaptive.py, planner.py, reconcile.py, registry.py (state machine + ledger),
                sim/ (trace-driven multi-worker vLLM simulator), pipeline.py (CLI)
experiments/    e3..e9 scripts that produced the numbers in docs/evolution-lab.html
tests/          pytest: router against a fake vLLM, evolve units, simulator invariants (CPU only)
loadgen/        workloads W1-W6, HOT, BATCH; open/closed loop; JSONL + summaries
planner/        compiler-aware heterogeneous placement simulator (measured + synthetic profiles)
bin/lic         every day-to-day command
results/        raw per-request records behind the numbers in the guide (git-ignored)
```

## Run (on latte)

```bash
cd ~/local-inference-cloud
bin/lic up          # build node image, create cluster, device plugin, push images, deploy (~10 min first time)
bin/lic status
bin/lic load W1 --rate 16 --duration 30 --out results/x.jsonl --tag try
bin/lic gpu-off     # give the GPU back to llama-swap (pauses KEDA, scales vLLM to 0)
bin/lic gpu-on
bin/lic down        # delete the cluster

# evolution lab
bin/lic ev discover                       # discovery job -> contract docs + change events
bin/lic ev dataset --tags e8x-pd,e8x-hot  # experience -> transitions -> dataset gate
bin/lic ev train --dataset <id>           # OSL predictor, ISL/service calibration, bandit + OPE
bin/lic ev canary --version b0001 --fraction 0.3 ; bin/lic ev canary-report --version b0001 --tags ...
bin/lic ev plan ; bin/lic ev reconcile --version ds-...
bin/lic ev ledger                         # every transition, with evidence
bin/lic controller resume|pause|state
```

Tests (no GPU, no cluster):

```bash
uv venv .venv && uv pip install -p .venv -r router/requirements.txt -r evolve/requirements.txt pytest pytest-timeout
.venv/bin/python -m pytest -q
```

From the Mac: `ssh -N -L 8080:127.0.0.1:8080 latte`, then
http://localhost:8080/grafana, http://localhost:8080/prometheus, http://localhost:8080/v1.

Requirements on the host: Docker with the NVIDIA runtime, `k3d`, `kubectl`, `helm` in `~/.local/bin`,
`uv` for the loadgen venv (`uv venv .venv && uv pip install -p .venv httpx pyyaml`), and Qwen3-1.7B
in `~/.cache/huggingface` (`hf download Qwen/Qwen3-1.7B`). No sudo is needed.

## Limits

The four GPU "slots" are time-slices of one card. They share SMs, memory bandwidth and the 32 GB
of memory, so this lab is a testbed for control-plane behaviour (routing, admission, rollouts,
drains, autoscaling loops, metrics-driven diagnosis), not for multi-GPU scale-out numbers.
