"""Runtime & serving analyzer (lab 06-4): what is actually running, and does it match the plan.

  - every vLLM Deployment: image, model, revision, engine flags, desired vs ready replicas
  - per pod (Prometheus vllm:cache_config_info): real KV capacity in tokens, block size
  - drift: pods of one pool with different flags/images; KV capacity different from the model
    analyzer's prediction; preemptions; router policy version
"""
from __future__ import annotations

from evolve.contract import envelope


def parse_args(args: list[str]) -> dict:
    out: dict = {"model": args[0] if args and not args[0].startswith("--") else None}
    for a in args:
        if a.startswith("--"):
            k, _, v = a[2:].partition("=")
            out[k] = v if v else True
    return out


def discover(prom, kube, ns: str = "lic", router_state: dict | None = None, model_docs: list[dict] | None = None) -> dict:
    deps = kube.get("Deployment", ns, selector="app%3Dvllm").get("items", [])
    pools = {}
    for d in deps:
        c = d["spec"]["template"]["spec"]["containers"][0]
        lab = d["spec"]["template"]["metadata"]["labels"]
        pools[d["metadata"]["name"]] = {
            "pool": lab.get("pool"), "track": lab.get("track"), "image": c["image"], "engine": parse_args(c.get("args", [])),
            "replicas": d["spec"].get("replicas", 0), "ready": d.get("status", {}).get("readyReplicas", 0) or 0,
            "gpu_per_replica": int(c.get("resources", {}).get("requests", {}).get("nvidia.com/gpu", 0)),
        }
    pods = {}
    for m, _ in prom.query("vllm:cache_config_info"):
        pods[m["pod"]] = {"pool": m.get("pool"), "track": m.get("track"), "kv_cache_size_tokens": int(m.get("kv_cache_size_tokens", 0)),
                          "block_size": int(m.get("block_size", 0)), "kv_cache_memory_bytes": int(m.get("kv_cache_memory_bytes", 0) or 0),
                          "prefix_caching": m.get("enable_prefix_caching")}
    preempt = {m.get("pod"): v for m, v in prom.query("sum by (pod) (increase(vllm:num_preemptions_total[5m]))")}
    facts = {"deployments": pools, "pods": pods,
             "router": {k: (router_state or {}).get(k) for k in ("policy", "profile", "policy_version", "cfg_rev")}}
    derived, conf, anomalies = {}, {}, []
    by_pool: dict[str, set] = {}
    for p in pods.values():
        by_pool.setdefault((p["pool"], p["track"]), set()).add(p["kv_cache_size_tokens"])
    derived["kv_tokens_per_worker"] = {f"{k[0]}/{k[1]}": max(v) for k, v in by_pool.items()}
    conf["kv_tokens_per_worker"] = {"kind": "measured", "score": 1.0, "why": "vllm:cache_config_info.kv_cache_size_tokens"}
    for k, v in by_pool.items():
        if len(v) > 1:
            anomalies.append({"kind": "config_drift", "pool": k, "why": f"pods report different KV capacities {sorted(v)}"})
    # prediction check: model analyzer's bytes/token vs what vLLM allocated
    if model_docs:
        kvpt = {d["facts"]["model_id"]: d["derived_features"].get("kv_bytes_per_token") for d in model_docs}
        checks = {}
        for name, dp in pools.items():
            mid = dp["engine"].get("model")
            pod_caps = [p for p in pods.values() if p["pool"] == dp["pool"] and p["track"] == dp["track"]]
            if mid in kvpt and kvpt[mid] and pod_caps and pod_caps[0]["kv_cache_memory_bytes"]:
                pred = pod_caps[0]["kv_cache_memory_bytes"] / kvpt[mid]
                meas = pod_caps[0]["kv_cache_size_tokens"]
                checks[name] = {"predicted_tokens": int(pred), "measured_tokens": meas, "ratio": round(meas / pred, 4)}
                if abs(meas / pred - 1) > 0.05:
                    anomalies.append({"kind": "model_profile_mismatch", "deployment": name,
                                      "why": f"KV tokens predicted {int(pred)} vs measured {meas}"})
        derived["kv_prediction_check"] = checks
        conf["kv_prediction_check"] = {"kind": "derived", "score": 1.0, "why": "kv_cache_memory_bytes / model kv_bytes_per_token"}
    for name, dp in pools.items():
        if dp["replicas"] != dp["ready"]:
            anomalies.append({"kind": "not_ready", "deployment": name, "why": f"{dp['ready']}/{dp['replicas']} ready"})
    for pod, v in preempt.items():
        if v > 50:
            anomalies.append({"kind": "preemption_storm", "pod": pod, "why": f"{v:.0f} preemptions in 5 min"})
    derived["anomalies"] = len(anomalies)
    conf["anomalies"] = {"kind": "derived", "score": 0.8, "why": "rules in analyzers/runtime.py"}
    return envelope("runtime-analyzer", f"namespace/{ns}", facts, derived, conf,
                    ["k8s:/apis/apps/v1/deployments", "promql:vllm:cache_config_info", "promql:vllm:num_preemptions_total",
                     "router:/admin/state"], ttl_s=300, observations={"anomalies": anomalies, "preemptions_5m": preempt})
