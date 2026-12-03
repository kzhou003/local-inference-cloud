"""Episode builder (lab 08, steps 2-4): decision + outcome rows -> request-level transitions.

One transition per routed attempt:
    x           arrival-time context features (logged by the router at decision time)
    arm         the action: cost-model profile (or the policy name for non-cost policies)
    propensity  P(arm | x) under the behaviour policy, logged at decision time
    reward      reward_v1 (versioned, below), computed from the outcome row
    labels      completion_tokens (the OSL label), failure / censoring / severe-miss flags

Rejected requests have no action, so they are not bandit transitions, but they are kept as
safety rows (admission labels) instead of being silently dropped.

Censoring: a client cancel says nothing about the server, so the row is kept with
censored=True and excluded from reward training; a worker failure is a real (bad) outcome.
"""
from __future__ import annotations

import math

REWARD_VERSION = "reward_v1"
FAIL_STATUSES = {"upstream_cut", "upstream_error", "connect_error", "500", "502", "503", "504"}


def reward_v1(slo_met: bool, failed: bool, ttft: float | None, slo_ttft: float) -> float:
    """+1 for an SLO-attaining answer, -1 for a failure, minus a bounded TTFT penalty in [0, 0.2]
    so that among SLO-meeting choices the faster one is preferred. Bounded on purpose: one 60 s
    outlier must not dominate a linear model's fit."""
    pen = 0.2 if ttft is None else 0.2 * min(ttft / slo_ttft, 5.0) / 5.0
    return float(slo_met) - float(failed) - pen


def build(exp: dict[str, list[dict]], slo_ttft: float = 1.0, slo_tpot: float = 0.05) -> dict:
    outs: dict[tuple, list[dict]] = {}
    for o in exp["outcome"]:
        outs.setdefault((o["request_id"], o.get("attempt", 0)), []).append(o)
    rows, safety, dupes = [], [], 0
    for d in exp["decision"]:
        key = (d["request_id"], d.get("attempt", 0))
        os_ = outs.get(key, [])
        if len(os_) > 1:
            dupes += 1
        o = os_[0] if os_ else None
        if d.get("action") is None:
            safety.append({"request_id": d["request_id"], "decision_ts": d["decision_ts"], "task": d["request"]["task"],
                           "reason": d.get("reject_reason"), "status": o.get("status") if o else None})
            continue
        status = str(o["status"]) if o else None
        censored = o is None or status == "client_cancel"
        failed = status in FAIL_STATUSES
        ttft = None
        if o and o.get("ttft_s") is not None:
            ttft = o["ttft_s"] + (o.get("queue_s") or 0.0)  # user-perceived: router queue + engine TTFT
        tpot = o.get("tpot_s") if o else None
        slo_met = bool(status == "200" and ttft is not None and ttft <= slo_ttft and (tpot is None or tpot <= slo_tpot))
        row = {
            "request_id": d["request_id"], "attempt": d.get("attempt", 0), "tag": d.get("tag"), "decision_ts": d["decision_ts"],
            "feature_max_ts": d.get("feature_max_ts", 0.0), "policy_version": d.get("policy_version"), "draw": d.get("draw"),
            "task": d["request"]["task"], "isl_est": d["request"]["isl_est"], "ceiling": d["request"]["ceiling"],
            "x": d.get("x") or {}, "arm": d["action"]["arm"], "worker": d["action"]["worker"],
            "candidates": [c["id"] for c in d.get("candidates") or []], "dist": d.get("dist") or {},
            "chosen_state": next((c for c in d.get("candidates") or [] if c["id"] == d["action"]["worker"]), {}),
            "propensity": d.get("propensity"), "shadow_arm": (d.get("shadow") or {}).get("arm"),
            "status": status, "censored": censored, "failed": failed, "ttft": ttft, "tpot": tpot,
            "e2e": o.get("e2e_s") if o else None, "osl": o.get("completion_tokens") if o else None,
            "prompt_tokens": o.get("prompt_tokens") if o else None, "slo_met": slo_met,
            "severe_miss": bool(ttft is not None and ttft > 5 * slo_ttft),
            "reward_version": REWARD_VERSION,
            "reward": None if censored else reward_v1(slo_met, failed, ttft, slo_ttft),
        }
        rows.append(row)
    rows.sort(key=lambda r: r["decision_ts"])
    return {"rows": rows, "safety": safety, "duplicate_outcomes": dupes,
            "orphan_outcomes": len(set(outs) - {(d["request_id"], d.get("attempt", 0)) for d in exp["decision"]}),
            "slo": {"ttft_s": slo_ttft, "tpot_s": slo_tpot}}


def split_chronological(rows: list[dict], frac=(0.6, 0.2, 0.2), gap_s: float = 5.0) -> dict[str, list[dict]]:
    """Train / validation / test by time, with a gap so a window's state does not leak into the
    next split through in-flight requests that straddle the boundary."""
    rows = sorted(rows, key=lambda r: r["decision_ts"])
    if not rows:
        return {"train": [], "val": [], "test": []}
    t0, t1 = rows[0]["decision_ts"], rows[-1]["decision_ts"]
    a = t0 + (t1 - t0) * frac[0]
    b = t0 + (t1 - t0) * (frac[0] + frac[1])
    return {"train": [r for r in rows if r["decision_ts"] < a - gap_s / 2],
            "val": [r for r in rows if a + gap_s / 2 <= r["decision_ts"] < b - gap_s / 2],
            "test": [r for r in rows if r["decision_ts"] >= b + gap_s / 2]}


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
