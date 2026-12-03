#!/usr/bin/env python3
"""Compiler-aware placement simulator (S10, playbook 8.4 and Phase 6).

For every (request class, hardware) pair it asks:
  feasible?   context fits, artifact supports the batch, SLO reachable at some batch size
  how fast?   TTFT = prefill (+ queueing via utilisation), TPOT at the chosen batch
  how cheap?  replicas (Little's law, headroom, min 1 per pool) x $/h, and $ per 1M output tokens

then compares three placement strategies over the traffic mix:
  latency-first   lowest predicted E2E for every class
  cost-first      cheapest feasible hardware, ignoring SLO
  slo-constrained cheapest hardware that meets the class SLO (with headroom)

and runs a sensitivity sweep: how does the plan change when the fast pool gets cheaper?

  python planner/placement.py [--profiles planner/profiles.yaml] [--sweep]
"""
from __future__ import annotations

import argparse
import math

import yaml


def interp(points: dict, x: float) -> float:
    """Piecewise-linear interpolation of {batch: tpot_ms}; flat beyond the last point."""
    ks = sorted(points)
    if x <= ks[0]:
        return points[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if x <= b:
            return points[a] + (points[b] - points[a]) * (x - a) / (b - a)
    return points[ks[-1]] * (1 + 0.25 * math.log2(x / ks[-1]))  # mild growth past the data


def operating_points(hw: dict, cls: dict, rate: float, headroom: float, enforce_slo: bool = True):
    """All batch sizes this hardware can run for the class, each with the replicas and $/h it
    implies for this class's traffic.

    The trap this models: a big batch is only cheap if traffic can fill it. Little's law gives
    the concurrency the class actually offers, L = rate x E2E. A pool needs
    ceil(L / (batch x (1 - headroom))) replicas and never fewer than 1, so a rare class on a
    big-batch chip pays for an almost empty machine (capacity fragmentation, Drill 10)."""
    ctx = cls["prompt"] + cls["output"]
    if ctx > hw["max_context"]:
        return []
    out = []
    max_b = min(hw.get("supported_max_batch", 512), int(hw["kv_tokens"] // ctx))
    for b in [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512]:
        if b > max_b:
            break
        tpot = interp(hw["tpot_ms"], b) / 1000
        ttft = (hw["prefill_ms_fixed"] + hw["prefill_ms_per_1k"] * cls["prompt"] / 1000) / 1000
        e2e = ttft + tpot * cls["output"]
        meets = tpot <= cls["slo_tpot_s"] and ttft <= cls["slo_ttft_s"]
        if enforce_slo and not meets:
            continue
        L = rate * e2e                                    # concurrent sequences of this class
        replicas = max(1, math.ceil(L / (b * (1 - headroom))))
        usd_h = replicas * hw["usd_per_hour"]
        usd_per_mtok = usd_h / (rate * cls["output"] * 3600) * 1e6 if rate else float("inf")
        fill = L / (replicas * b)                         # how full the batches really are
        out.append(dict(batch=b, tpot=tpot, ttft=ttft, e2e=e2e, L=L, replicas=replicas, usd_h=usd_h,
                        usd_per_mtok=usd_per_mtok, fill=fill, meets=meets))
    return out


def plan(profiles: dict, strategy: str, verbose: bool = True):
    hw_all, classes, tr = profiles["hardware"], profiles["classes"], profiles["traffic"]
    rows, total_usd_h, pools = [], 0.0, {}
    for cname, c in classes.items():
        rate = tr["requests_per_s"] * c["share"]
        cands = []
        for hname, h in hw_all.items():
            for op in operating_points(h, c, rate, tr["headroom"], enforce_slo=(strategy != "cost-first")):
                cands.append((hname, op))
        if not cands:
            rows.append((cname, "-", "no feasible hardware", 0.0))
            continue
        if strategy == "latency-first":
            hname, op = min(cands, key=lambda t: (t[1]["e2e"], t[1]["usd_h"]))
        else:
            hname, op = min(cands, key=lambda t: (t[1]["usd_h"], t[1]["e2e"]))
        pools[hname] = pools.get(hname, 0) + op["replicas"]
        total_usd_h += op["usd_h"]
        rows.append((cname, hname,
                     f"batch {op['batch']:>3} (filled {op['fill']:4.0%})  TTFT {op['ttft']*1000:5.0f}ms  TPOT {op['tpot']*1000:4.1f}ms"
                     f"  E2E {op['e2e']:5.1f}s  x{op['replicas']}  ${op['usd_h']:5.2f}/h  ${op['usd_per_mtok']:6.2f}/1M out tok"
                     + ("" if op["meets"] else "  ** misses SLO **"), op["usd_h"]))
    if verbose:
        print(f"\n### {strategy}")
        for cname, hname, desc, _ in rows:
            tag = "" if hname == "-" or hw_all[hname]["measured"] else " (synthetic)"
            print(f"  {cname:12s} -> {hname:18s}{tag:12s} {desc}")
        print("  pools: " + ", ".join(f"{k} x{v}" for k, v in pools.items())
              + f"   fleet ~${total_usd_h:.2f}/h at {tr['requests_per_s']} req/s")
    return total_usd_h, {r[0]: r[1] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="planner/profiles.yaml")
    ap.add_argument("--sweep", action="store_true", help="vary the fast pool's price and the traffic")
    ap.add_argument("--rate", type=float, help="override traffic.requests_per_s")
    a = ap.parse_args()
    profiles = yaml.safe_load(open(a.profiles))
    if a.rate:
        profiles["traffic"]["requests_per_s"] = a.rate
    print("Measured: rtx5090-vllm. Synthetic (for reasoning practice only): "
          + ", ".join(k for k, v in profiles["hardware"].items() if not v["measured"]))
    for s in ("latency-first", "cost-first", "slo-constrained"):
        plan(profiles, s)
    if a.sweep:
        print("\n### sensitivity: fast-gpu-compiled price vs SLO-constrained placement (fleet $/h)")
        base = profiles["hardware"]["fast-gpu-compiled"]["usd_per_hour"]
        for mult in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            profiles["hardware"]["fast-gpu-compiled"]["usd_per_hour"] = base * mult
            cost, assign = plan(profiles, "slo-constrained", verbose=False)
            print(f"  fast pool ${base*mult:5.2f}/h -> ${cost:7.2f}/h   " + ", ".join(f"{k}:{v}" for k, v in assign.items()))
        profiles["hardware"]["fast-gpu-compiled"]["usd_per_hour"] = base
        print("\n### sensitivity: traffic volume vs SLO-constrained placement")
        r0 = profiles["traffic"]["requests_per_s"]
        for r in (2, 10, 40, 200, 1000):
            profiles["traffic"]["requests_per_s"] = r
            cost, assign = plan(profiles, "slo-constrained", verbose=False)
            print(f"  {r:5d} req/s -> ${cost:8.2f}/h  ${cost / r:6.3f}/h per req/s   " + ", ".join(f"{k}:{v}" for k, v in assign.items()))
        profiles["traffic"]["requests_per_s"] = r0


if __name__ == "__main__":
    main()
