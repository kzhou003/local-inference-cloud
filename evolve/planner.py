"""Desired-state generator + validator (lab 07).

    analysis (contract docs) + learned artifacts  --plan-->  desired state (versioned, diffable)
    desired state + budgets                       --validate--> ok | reasons

The planner never runs shell commands; it writes data. Same inputs give the same revision
(idempotent), so a cron that finds nothing new produces no change event.

Rules (each one explainable in a sentence, each one tested):
  R1 KV capacity for reservation = measured kv_cache_size_tokens (runtime analyzer); the model
     analyzer's prediction is used only when nothing is running yet.
  R2 Reservation quantile per SLO class (interactive: p90) with the OSL table from the
     promoted predictor.
  R3 Preemptions with KV usage high: if GPU memory headroom allows, grow the KV budget by one
     step; otherwise cap max-num-seqs to what the reservation math says fits.
  R4 The ISL estimator's chars/token comes from the latest calibration fit.
  R5 The cost model's service curve (TPOT by batch size, prefill ms/token) comes from the latest
     fit on logged outcomes, not from the numbers measured once at install time.
"""
from __future__ import annotations

import copy
import hashlib
import json

GiB = 2**30
POD_OVERHEAD_BYTES = int(1.2 * GiB)   # CUDA context + activations + graphs beyond weights and KV (measured ~7 GB/pod in S1)


def revision(desired: dict) -> str:
    body = {k: v for k, v in desired.items() if k not in ("revision", "explain")}
    return "ds-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:10]


def parse_bytes(s) -> int:
    s = str(s)
    mult = {"K": 2**10, "M": 2**20, "G": 2**30}
    return int(float(s[:-1]) * mult[s[-1]]) if s[-1] in mult else int(s)


def plan(current: dict, analysis: dict, artifacts: dict, budgets: dict) -> dict:
    """current: desired state now in force. analysis: {"runtime","hardware","traffic","models"}.
    artifacts: {"osl_table", "isl_chars_per_token"}. Returns the new desired state with an explain list."""
    d = copy.deepcopy(current)
    explain = []
    rt = analysis.get("runtime") or {}
    kvmeas = (rt.get("derived_features") or {}).get("kv_tokens_per_worker", {})
    pool = d["worker_pools"]["interactive"]
    meas = kvmeas.get("interactive/stable")
    if meas:
        if d["routing"]["reservation"]["capacity_tokens"].get("interactive") != meas:
            explain.append(f"R1 capacity_tokens.interactive = {meas} (measured by vLLM)")
        d["routing"]["reservation"]["capacity_tokens"]["interactive"] = meas
    else:
        for m in analysis.get("models") or []:
            if m["facts"]["model_id"] == pool["model"] and m["derived_features"].get("kv_bytes_per_token"):
                pred = parse_bytes(pool["engine"]["kv-cache-memory-bytes"]) // m["derived_features"]["kv_bytes_per_token"]
                d["routing"]["reservation"]["capacity_tokens"]["interactive"] = int(pred)
                explain.append(f"R1 capacity_tokens.interactive = {int(pred)} (predicted; no measurement yet)")
    if artifacts.get("osl_table"):
        res = d["routing"]["reservation"]
        new = {"table": artifacts["osl_table"], "mode": "quantile", "quantile": budgets.get("reservation_quantile", "p90")}
        if any(res.get(k) != v for k, v in new.items()):
            res.update(new)
            explain.append(f"R2 reservation quantile {res['quantile']} from OSL predictor {artifacts.get('osl_version', '?')}")
    if artifacts.get("isl_chars_per_token") and d["routing"].get("isl_chars_per_token") != artifacts["isl_chars_per_token"]:
        d["routing"]["isl_chars_per_token"] = artifacts["isl_chars_per_token"]
        explain.append(f"R4 isl_chars_per_token = {artifacts['isl_chars_per_token']}")
    # R5 the cost model's service curve, re-fitted from experience
    sm = artifacts.get("service_model")
    if sm and d["routing"].get("service_model") != sm:
        d["routing"]["service_model"] = sm
        explain.append(f"R5 service model {artifacts.get('service_version', '?')}: TPOT ms by batch {sm.get('tpot_ms')}")
    # R3
    obs = rt.get("observations") or {}
    storm = any(a["kind"] == "preemption_storm" for a in obs.get("anomalies", []))
    if storm:
        hw = analysis.get("hardware") or {}
        total = sum(g.get("memory_total_bytes", 0) for g in (hw.get("facts") or {}).get("gpus", []))
        used = sum(v.get("memory_used_bytes", 0) for v in ((hw.get("observations") or {}).get("gpu") or {}).values())
        kv_now = parse_bytes(pool["engine"]["kv-cache-memory-bytes"])
        step = parse_bytes(budgets.get("kv_step", "1024M"))
        headroom = total * budgets.get("gpu_memory_max_frac", 0.9) - used
        need = step * (pool["replicas"] + 1)  # every replica grows, plus the canary that tests it
        if headroom >= need and kv_now + step <= parse_bytes(budgets.get("kv_max", "6144M")):
            pool["engine"]["kv-cache-memory-bytes"] = f"{(kv_now + step) // 2**20}M"
            explain.append(f"R3 preemption storm, {headroom / GiB:.1f} GiB headroom >= {need / GiB:.1f} GiB: "
                           f"KV {kv_now // 2**20}M -> {(kv_now + step) // 2**20}M")
        else:
            table = d["routing"]["reservation"].get("table") or {}
            mix = ((analysis.get("traffic") or {}).get("facts") or {}).get("tasks", {})
            q = d["routing"]["reservation"].get("quantile", "p90")
            per_req = sum(v["share"] * (v["isl_p50"] + table.get(t, table.get("*", {})).get(q, 256)) for t, v in mix.items()) or 1024
            cap = d["routing"]["reservation"]["capacity_tokens"].get("interactive", 0)
            seqs = max(8, int(cap / per_req))
            if seqs < int(pool["engine"].get("max-num-seqs", 256)):
                pool["engine"]["max-num-seqs"] = str(seqs)
                explain.append(f"R3 preemption storm, no memory headroom ({headroom / GiB:.1f} GiB): max-num-seqs -> {seqs} "
                               f"(capacity {cap} / {per_req:.0f} tokens per request at {q})")
    d["explain"] = explain
    d["revision"] = revision(d)
    return d


def validate(desired: dict, analysis: dict, budgets: dict) -> dict:
    errs, checks = [], {}
    hw = (analysis.get("hardware") or {}).get("derived_features") or {}
    slots = hw.get("schedulable_gpu_slots", 0)
    pools = desired["worker_pools"]
    need_slots = sum(p["replicas"] * p.get("gpu_per_replica", 1) for p in pools.values()) + budgets.get("surge_slots", 1)
    checks["gpu_slots"] = {"need": need_slots, "have": slots}
    if slots and need_slots > slots:
        errs.append(f"needs {need_slots} GPU slots (incl. rollout surge), cluster has {slots}")
    models = {m["facts"]["model_id"]: m for m in analysis.get("models") or []}
    hwf = (analysis.get("hardware") or {}).get("facts") or {}
    total_mem = sum(g.get("memory_total_bytes", 0) for g in hwf.get("gpus", []))
    mem = 0
    for name, p in pools.items():
        m = models.get(p["model"])
        if not m:
            errs.append(f"{name}: model {p['model']} not in the model inventory")
            continue
        df, f = m["derived_features"], m["facts"]
        if not df.get("is_text_llm"):
            errs.append(f"{name}: {p['model']} is not a text LLM")
        mml = int(p["engine"].get("max-model-len", 0))
        if f.get("max_position_embeddings") and mml > f["max_position_embeddings"]:
            errs.append(f"{name}: max-model-len {mml} > model limit {f['max_position_embeddings']}")
        kv = parse_bytes(p["engine"]["kv-cache-memory-bytes"])
        kv_tokens = kv // df["kv_bytes_per_token"]
        if kv_tokens < mml:
            errs.append(f"{name}: KV budget holds {kv_tokens} tokens < max-model-len {mml}")
        per_pod = int(df["weight_gib"] * GiB) + kv + POD_OVERHEAD_BYTES
        mem += per_pod * (p["replicas"] + budgets.get("surge_slots", 1))
        checks[f"{name}.per_pod_gib"] = round(per_pod / GiB, 2)
    used_other = budgets.get("reserved_other_bytes", 0)
    checks["gpu_memory"] = {"need_gib": round(mem / GiB, 2), "budget_gib": round((total_mem * budgets.get("gpu_memory_max_frac", 0.9) - used_other) / GiB, 2)}
    if total_mem and mem > total_mem * budgets.get("gpu_memory_max_frac", 0.9) - used_other:
        errs.append(f"GPU memory: plan needs {mem / GiB:.1f} GiB incl. surge, budget {checks['gpu_memory']['budget_gib']} GiB")
    r = desired["routing"]
    if r["reservation"].get("mode") == "quantile":
        tr = ((analysis.get("traffic") or {}).get("facts") or {}).get("tasks", {})
        missing = [t for t in tr if t not in r["reservation"].get("table", {})] if "*" not in r["reservation"].get("table", {}) else []
        if missing:
            errs.append(f"reservation table has no quantiles for tasks {missing}")
        if not r["reservation"].get("capacity_tokens", {}).get("interactive"):
            errs.append("reservation on but capacity_tokens.interactive unknown")
    if r.get("policy") not in ("rr", "least", "p2c", "session", "prefix", "cache_load", "workload", "cost", "learned"):
        errs.append(f"unknown router policy {r.get('policy')}")
    return {"ok": not errs, "errors": errs, "checks": checks}


def diff(desired: dict, observed: dict) -> list[dict]:
    """Minimal change set. observed has the same shape as desired (built by the reconciler)."""
    acts = []
    for name, p in desired["worker_pools"].items():
        o = observed["worker_pools"].get(name)
        if o is None:
            acts.append({"kind": "create_pool", "pool": name})
            continue
        eng = {k: v for k, v in p["engine"].items() if str(o["engine"].get(k)) != str(v)}
        if eng or p["model"] != o["model"] or p.get("revision") != o.get("revision"):
            acts.append({"kind": "worker_canary", "pool": name, "engine_changes": eng})
    rd, ro = desired["routing"], observed["routing"]
    rchg = {}
    for k in ("policy", "profile", "isl_chars_per_token", "service_model"):
        if k in rd and json.dumps(rd.get(k), sort_keys=True) != json.dumps(ro.get(k), sort_keys=True):
            rchg[k] = rd.get(k)
    res_d = {k: rd["reservation"].get(k) for k in ("mode", "quantile", "table", "capacity_tokens")}
    res_o = {k: ro.get("reservation", {}).get(k) for k in res_d}
    if json.dumps(res_d, sort_keys=True) != json.dumps(res_o, sort_keys=True):
        rchg["reservation"] = res_d
    if rchg:
        acts.append({"kind": "router_patch", "change": rchg})
    return acts
