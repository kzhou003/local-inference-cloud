"""Hardware analyzer (lab 06-2): GPU inventory and the schedulable shape of the cluster.

Sources: the GPU exporter (nvidia-smi via Prometheus) for device facts, the Kubernetes Node API
for what the scheduler sees. Keeping both matters on this box: nvidia-smi sees ONE RTX 5090,
the scheduler sees nvidia.com/gpu: 4 (time-slicing). A planner that read only the scheduler
would think it has four GPUs' worth of memory and bandwidth.

Facts vs inferred capability: pcie_link_gen_current reads 1 on an idle 5090 (power saving) and
rises under load. It is a fact about this instant, not the link's capability; the capability
comes from *_max. Benchmarks (P2P, NCCL) are separate, intrusive jobs and are not run here.
"""
from __future__ import annotations

from evolve.contract import envelope

GPU_METRICS = ["memory_total_bytes", "compute_cap", "pcie_link_gen_max", "pcie_link_width_max",
               "power_limit_watts", "clocks_max_sm_clock_hz", "clocks_max_memory_clock_hz"]
VOLATILE = ["memory_used_bytes", "pcie_link_gen_current", "utilization_gpu_ratio", "power_draw_watts"]


def discover(prom, kube) -> list[dict]:
    docs = []
    gpus: dict[str, dict] = {}
    for m, _ in prom.query("nvidia_smi_gpu_info"):
        gpus[m["uuid"]] = {"name": m.get("name"), "uuid": m["uuid"], "driver_version": m.get("driver_version"),
                           "vbios": m.get("vbios_version")}
    for name in GPU_METRICS:
        for m, v in prom.query(f"nvidia_smi_{name}"):
            if m.get("uuid") in gpus:
                gpus[m["uuid"]][name] = v
    obs = {}
    for name in VOLATILE:
        for m, v in prom.query(f"nvidia_smi_{name}"):
            obs.setdefault(m.get("uuid", "?"), {})[name] = v
    nodes = kube.get("Node").get("items", [])
    sched = {}
    for n in nodes:
        st = n["status"]
        sched[n["metadata"]["name"]] = {
            "labels": {k: v for k, v in n["metadata"].get("labels", {}).items() if k.startswith(("lic.dev", "nvidia.com"))},
            "allocatable_gpu": int(st.get("allocatable", {}).get("nvidia.com/gpu", 0)),
            "cpu": st.get("capacity", {}).get("cpu"), "memory": st.get("capacity", {}).get("memory"),
            "kubelet": st.get("nodeInfo", {}).get("kubeletVersion"), "runtime": st.get("nodeInfo", {}).get("containerRuntimeVersion"),
        }
    physical = len(gpus)
    slots = sum(v["allocatable_gpu"] for v in sched.values())
    total_mem = sum(g.get("memory_total_bytes", 0) for g in gpus.values())
    facts = {"gpus": list(gpus.values()), "nodes": sched}
    derived = {
        "physical_gpus": physical,
        "schedulable_gpu_slots": slots,
        "slots_per_physical_gpu": round(slots / physical, 2) if physical else None,
        "isolation": "time-slicing (shared SMs, bandwidth and memory)" if physical and slots > physical else "exclusive",
        "memory_per_slot_bytes_if_split_evenly": int(total_mem / slots) if slots else None,
        "serving_shapes": ["single-GPU replicas"] + (["TP/PP across GPUs"] if physical > 1 else []),
    }
    conf = {
        "physical_gpus": {"kind": "measured", "score": 1.0, "why": "nvidia_smi_gpu_info series"},
        "schedulable_gpu_slots": {"kind": "measured", "score": 1.0, "why": "Node.status.allocatable"},
        "slots_per_physical_gpu": {"kind": "derived", "score": 1.0, "why": "slots / physical"},
        "isolation": {"kind": "derived", "score": 0.9, "why": "slots > physical implies sharing"},
        "memory_per_slot_bytes_if_split_evenly": {"kind": "derived", "score": 0.3,
                                                  "why": "time-slicing does not partition memory; a budget, not a limit"},
        "serving_shapes": {"kind": "derived", "score": 0.6, "why": "no NVLink/P2P probe run; single GPU only"},
    }
    docs.append(envelope("hardware-discovery", "cluster/lic", facts, derived, conf,
                         ["promql:nvidia_smi_gpu_info", "promql:nvidia_smi_*", "k8s:/api/v1/nodes"], ttl_s=600,
                         observations={"gpu": obs}))
    return docs
