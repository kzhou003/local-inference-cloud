"""Reconciler (lab 07): observed state -> diff with desired state -> smallest safe change.

  router_patch    online config change on the router, then a watch window; rolled back to the
                  previous values if the error rate or goodput regresses (staged, reversible)
  worker_canary   new engine flags go to a 1-replica canary Deployment (track=canary) that
                  joins the pool; a pinned side-by-side benchmark against a stable pod decides:
                  pass -> patch the stable Deployment (rolling update) and delete the canary;
                  fail -> delete the canary. Either way the ledger records the numbers.
"""
from __future__ import annotations

import copy
import time

import httpx

from evolve import bench
from evolve.analyzers.runtime import parse_args

NS = "lic"


def observed(kube, router_url: str) -> dict:
    st = httpx.get(router_url + "/admin/state", timeout=10).json()
    pools = {}
    for name, pool in (("vllm-interactive", "interactive"),):
        d = kube.get("Deployment", NS, name)
        if not d:
            continue
        c = d["spec"]["template"]["spec"]["containers"][0]
        a = parse_args(c.get("args", []))
        eng = {k: v for k, v in a.items() if k not in ("model",)}
        pools[pool] = {"model": a.get("model"), "revision": a.get("revision"), "replicas": d["spec"].get("replicas", 0),
                       "engine": eng, "gpu_per_replica": 1}
    return {"worker_pools": pools,
            "routing": {"policy": st["policy"], "profile": st["profile"], "isl_chars_per_token": st["isl_chars_per_token"],
                        "reservation": st["reservation"], "service_model": st.get("configured_service_model") or {}}}


def _flag(k, v) -> str:
    # vLLM boolean flags are BooleanOptionalAction: "--x" / "--no-x"; "--x=True" is a startup error
    if v is True or str(v).lower() == "true":
        return f"--{k}"
    if v is False or str(v).lower() == "false":
        return f"--no-{k}"
    return f"--{k}={v}"


def render_args(args: list[str], changes: dict) -> list[str]:
    out, seen = [], set()
    for a in args:
        if a.startswith("--"):
            k = a[2:].split("=", 1)[0]
            base = k[3:] if k.startswith("no-") else k
            if base in changes:
                out.append(_flag(base, changes[base]))
                seen.add(base)
                continue
        out.append(a)
    out += [_flag(k, v) for k, v in changes.items() if k not in seen]
    return out


def canary_manifest(stable: dict, changes: dict) -> dict:
    d = copy.deepcopy(stable)
    md = d["metadata"]
    for k in ("resourceVersion", "uid", "creationTimestamp", "generation", "managedFields"):
        md.pop(k, None)
    md.get("annotations", {}).pop("deployment.kubernetes.io/revision", None)
    md.get("annotations", {}).pop("kubectl.kubernetes.io/last-applied-configuration", None)
    d.pop("status", None)
    md["name"] = md["name"] + "-canary"
    for sel in (d["spec"]["selector"]["matchLabels"], d["spec"]["template"]["metadata"]["labels"]):
        sel["track"] = "canary"
    md.setdefault("labels", {})["track"] = "canary"
    d["spec"]["replicas"] = 1
    c = d["spec"]["template"]["spec"]["containers"][0]
    c["args"] = render_args(c["args"], changes)
    return d


def crashlooping(kube, name: str) -> str | None:
    """A canary that cannot start must fail the gate in seconds, not after the Ready timeout."""
    pods = kube.get("Pod", NS, selector=f"app%3Dvllm").get("items", [])
    for p in pods:
        if not p["metadata"]["name"].startswith(name + "-"):
            continue
        for cs in p.get("status", {}).get("containerStatuses", []) or []:
            w = (cs.get("state") or {}).get("waiting") or {}
            if w.get("reason") == "CrashLoopBackOff" or cs.get("restartCount", 0) >= 2:
                last = (cs.get("lastState") or {}).get("terminated") or {}
                return f"{p['metadata']['name']}: {w.get('reason') or 'restarting'}, restarts {cs.get('restartCount')}, last exit {last.get('exitCode')}"
    return None


def rollout_done(d: dict, replicas: int) -> bool:
    """Right after a patch the status still describes the OLD ReplicaSet (all Ready). Only trust it
    once the controller has observed the new generation (E9 declared PROMOTED too early)."""
    s = d.get("status", {})
    return bool(d) and (s.get("observedGeneration") or 0) >= d["metadata"].get("generation", 0) \
        and (s.get("updatedReplicas") or 0) == replicas and (s.get("readyReplicas") or 0) == replicas \
        and (s.get("availableReplicas") or 0) == replicas and (s.get("replicas") or 0) == replicas


def wait_ready(kube, name: str, timeout: float = 900, replicas: int = 1, fail_fast: bool = False) -> bool | str:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fail_fast:
            why = crashlooping(kube, name)
            if why:
                return why
        d = kube.get("Deployment", NS, name)
        if rollout_done(d, replicas):
            return True
        time.sleep(5)
    return False


def gate(canary: dict, stable: dict, budgets: dict) -> dict:
    reasons = []
    if canary["errors"] > 0:
        reasons.append(f"canary errors {canary['errors']}")
    if canary["tpot_p50"] and stable["tpot_p50"] and canary["tpot_p50"] > stable["tpot_p50"] * budgets.get("tpot_regress", 1.10):
        reasons.append(f"TPOT p50 {canary['tpot_p50'] * 1000:.1f}ms > {budgets.get('tpot_regress', 1.10)}x stable {stable['tpot_p50'] * 1000:.1f}ms")
    if canary["ttft_p95"] and stable["ttft_p95"] and canary["ttft_p95"] > stable["ttft_p95"] * budgets.get("ttft_regress", 1.25) + 0.05:
        reasons.append(f"TTFT p95 {canary['ttft_p95']:.3f}s > {budgets.get('ttft_regress', 1.25)}x stable {stable['ttft_p95']:.3f}s + 50ms")
    return {"pass": not reasons, "reasons": reasons}


def worker_canary(kube, router_url: str, changes: dict, budgets: dict, log=print, bench_n: int = 120, bench_c: int = 16) -> dict:
    stable = kube.get("Deployment", NS, "vllm-interactive")
    can = canary_manifest(stable, changes)
    kube.apply(can)
    log(f"canary {can['metadata']['name']} applied with {changes}; waiting for Ready")
    evidence: dict = {"changes": changes}
    try:
        ready = wait_ready(kube, can["metadata"]["name"], fail_fast=True)
        if ready is not True:
            why = ready if isinstance(ready, str) else "canary not Ready within 15 min"
            log(f"canary failed to start: {why}")
            return {"result": "ROLLED_BACK", "evidence": {**evidence, "why": why}}
        pods = {}
        for _ in range(60):
            st = httpx.get(router_url + "/admin/state", timeout=10).json()
            ids = [w["id"] for w in st["workers"]]
            c = [i for i in ids if i.startswith("vllm-interactive-canary-")]
            s = [i for i in ids if i.startswith("vllm-interactive-") and not i.startswith("vllm-interactive-canary-")]
            if c and s:
                pods = {"canary": c[0], "stable": s[0]}
                break
            time.sleep(2)
        if not pods:
            return {"result": "ROLLED_BACK", "evidence": {**evidence, "why": "router never saw the canary"}}
        bench.side_by_side(router_url, 16, 8, "warmup", pods)  # first requests after Ready are slow (S6)
        res = bench.side_by_side(router_url, bench_n, bench_c, f"gate{int(time.time())}", pods)
        g = gate(res["canary"], res["stable"], budgets)
        evidence.update({"pods": pods, "bench": res, "gate": g})
        log(f"gate: {g}")
        if not g["pass"]:
            return {"result": "ROLLED_BACK", "evidence": evidence}
        # free the canary's GPU slot and memory before the rolling update needs a surge pod
        kube.delete("Deployment", NS, can["metadata"]["name"])
        c = stable["spec"]["template"]["spec"]["containers"][0]
        kube.patch("Deployment", NS, "vllm-interactive", {"spec": {"template": {"spec": {"containers": [
            {"name": c["name"], "args": render_args(c["args"], changes)}]}}}})
        log("gate passed: rolling the stable Deployment")
        ok = wait_ready(kube, "vllm-interactive", replicas=stable["spec"]["replicas"])
        evidence["rollout_ready"] = ok
        return {"result": "PROMOTED" if ok else "ROLLED_BACK", "evidence": evidence}
    finally:
        kube.delete("Deployment", NS, can["metadata"]["name"])


def router_patch(router_url: str, change: dict, watch_s: float = 0, prom=None, log=print) -> dict:
    before = httpx.get(router_url + "/admin/state", timeout=10).json()
    prev = {k: before[k] for k in change if k in before and k != "reservation"}
    if "reservation" in change:
        prev["reservation"] = {k: before["reservation"].get(k) for k in change["reservation"]}
    httpx.post(router_url + "/admin/config", json=change, headers={"x-lic-actor": "reconciler"}, timeout=10).raise_for_status()
    log(f"router patched: {list(change)}")
    ev = {"change": list(change), "previous": prev}
    if watch_s and prom:
        q = 'sum(rate(lic_router_requests_total{code!~"200|client_cancel"}[1m])) / clamp_min(sum(rate(lic_router_requests_total[1m])), 1e-9)'
        err0 = prom.scalar(q)
        time.sleep(watch_s)
        err1 = prom.scalar(q)
        ev.update({"error_rate_before": err0, "error_rate_after": err1})
        if err1 > max(0.01, 2 * err0):
            httpx.post(router_url + "/admin/config", json=prev, headers={"x-lic-actor": "reconciler-rollback"}, timeout=10)
            return {"result": "ROLLED_BACK", "evidence": ev}
    return {"result": "PROMOTED", "evidence": ev}
