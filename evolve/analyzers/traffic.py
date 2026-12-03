"""Traffic analyzer (lab 06-3): what the workload looks like now, and when it changed.

Arrival-time view (decision rows): rate, burstiness, task mix, prompt lengths, prefix reuse.
Label view (outcome rows): real output lengths. The two are reported separately on purpose:
OSL is a training label, never an arrival-time feature (lab 06-3, last paragraph).

Change points: consecutive windows are compared on rate (x2 / x0.5), task mix (total
variation distance) and prefix reuse. A change point starts a new regime; the adaptive
controller uses the same signals online (controllers/adaptive.py), this offline version labels
episodes for the dataset and raises drift alerts for the planner.
"""
from __future__ import annotations

import math
import statistics

from evolve.contract import envelope


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f, c = math.floor(k), math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


def tvd(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys)


def windows(decisions: list[dict], width_s: float = 10.0) -> list[dict]:
    ds = sorted((d for d in decisions if d.get("attempt", 0) == 0), key=lambda d: d["decision_ts"])
    if not ds:
        return []
    t0 = ds[0]["decision_ts"]
    buckets: dict[int, list[dict]] = {}
    for d in ds:
        buckets.setdefault(int((d["decision_ts"] - t0) // width_s), []).append(d)
    out = []
    for i in range(max(buckets) + 1):
        b = buckets.get(i, [])
        n = len(b)
        mix: dict[str, float] = {}
        for d in b:
            mix[d["request"]["task"]] = mix.get(d["request"]["task"], 0) + 1 / n
        reuse = [max((c.get("overlap_blocks") or 0 for c in d.get("candidates") or []), default=0) / max(1, d["request"].get("blocks") or 1)
                 for d in b if d.get("action")]
        ts = [d["decision_ts"] for d in b]
        gaps = [y - x for x, y in zip(ts, ts[1:])]
        cv = statistics.pstdev(gaps) / statistics.mean(gaps) if len(gaps) > 2 and statistics.mean(gaps) > 0 else None
        out.append({"start": t0 + i * width_s, "n": n, "rate": n / width_s, "mix": mix,
                    "reuse": statistics.mean(reuse) if reuse else 0.0, "cv": cv,
                    "isl_p50": pct([d["request"]["isl_est"] for d in b], 50) if b else None,
                    "rejected": sum(1 for d in b if not d.get("action"))})
    return out


def change_points(ws: list[dict], min_n: int = 5, rate_ratio: float = 2.0, mix_tvd: float = 0.3, reuse_delta: float = 0.3) -> list[dict]:
    cps = []
    ref = None
    for i, w in enumerate(ws):
        if w["n"] < min_n:
            continue
        if ref is None:
            ref = w
            continue
        why = []
        if w["rate"] > ref["rate"] * rate_ratio or w["rate"] < ref["rate"] / rate_ratio:
            why.append(f"rate {ref['rate']:.1f}->{w['rate']:.1f}/s")
        if tvd(w["mix"], ref["mix"]) > mix_tvd:
            why.append(f"task mix TVD {tvd(w['mix'], ref['mix']):.2f}")
        if abs(w["reuse"] - ref["reuse"]) > reuse_delta:
            why.append(f"prefix reuse {ref['reuse']:.2f}->{w['reuse']:.2f}")
        if why:
            cps.append({"at": w["start"], "window": i, "why": why})
            ref = w
        else:  # slow EWMA of the reference so gradual drift is also caught eventually
            ref = {**ref, "rate": 0.8 * ref["rate"] + 0.2 * w["rate"], "reuse": 0.8 * ref["reuse"] + 0.2 * w["reuse"],
                   "mix": {k: 0.8 * ref["mix"].get(k, 0) + 0.2 * w["mix"].get(k, 0) for k in set(ref["mix"]) | set(w["mix"])}}
    return cps


def regime_label(w: dict, capacity_rps: float) -> str:
    load = "overload" if w["rate"] > capacity_rps else "loaded" if w["rate"] > 0.6 * capacity_rps else "calm"
    cache = "cache-hot" if w["reuse"] > 0.5 else "cache-cold"
    return f"{load}/{cache}"


def analyze(exp: dict[str, list[dict]], width_s: float = 10.0, capacity_rps: float = 50.0) -> tuple[dict, list[dict], list[dict]]:
    dec, outc = exp["decision"], exp["outcome"]
    ws = windows(dec, width_s)
    cps = change_points(ws)
    timeline = [{**{k: w[k] for k in ("start", "n", "rate", "reuse", "rejected")}, "regime": regime_label(w, capacity_rps)}
                for w in ws]
    first = [d for d in dec if d.get("attempt", 0) == 0]
    tasks: dict[str, list[int]] = {}
    for d in first:
        tasks.setdefault(d["request"]["task"], []).append(d["request"]["isl_est"])
    osl: dict[str, list[int]] = {}
    task_of = {d["request_id"]: d["request"]["task"] for d in first}
    for o in outc:
        if o.get("completion_tokens") is not None and o["request_id"] in task_of:
            osl.setdefault(task_of[o["request_id"]], []).append(o["completion_tokens"])
    rates = [w["rate"] for w in ws if w["n"]]
    facts = {
        "requests": len(first), "windows": len(ws), "window_s": width_s,
        "span_s": round(ws[-1]["start"] + width_s - ws[0]["start"], 1) if ws else 0,
        "tasks": {t: {"share": round(len(v) / max(1, len(first)), 3), "isl_p50": pct(v, 50), "isl_p95": pct(v, 95)}
                  for t, v in sorted(tasks.items())},
        "osl_label": {t: {"n": len(v), "p50": pct(v, 50), "p90": pct(v, 90), "p99": pct(v, 99)} for t, v in sorted(osl.items())},
    }
    cvs = [w["cv"] for w in ws if w["cv"] is not None]
    derived = {
        "rate_mean": round(statistics.mean(rates), 2) if rates else 0.0,
        "rate_p95": round(pct(rates, 95), 2) if rates else 0.0,
        "burstiness_cv": round(statistics.median(cvs), 2) if cvs else None,
        "prefix_reuse_mean": round(statistics.mean(w["reuse"] for w in ws), 3) if ws else 0.0,
        "change_points": len(cps),
        "regimes": sorted({t["regime"] for t in timeline}),
    }
    conf = {k: {"kind": "measured", "score": 0.9, "why": "computed from router decision rows"} for k in derived}
    conf["burstiness_cv"] = {"kind": "derived", "score": 0.6, "why": "inter-arrival CV inside 10 s windows; Poisson ~ 1"}
    conf["prefix_reuse_mean"] = {"kind": "derived", "score": 0.6,
                                 "why": "router's predicted overlap, not the engine's real hits (see S3)"}
    alerts = [{"kind": "traffic_drift", "at": c["at"], "why": c["why"]} for c in cps]
    doc = envelope("traffic-analyzer", "pool/interactive", facts, derived, conf,
                   [f"experience:{len(dec)} decision rows", f"experience:{len(outc)} outcome rows"], ttl_s=900)
    return doc, timeline, alerts
