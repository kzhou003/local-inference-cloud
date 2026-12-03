"""Stage 1-3 of the evolution lab: a workload-aware, cache-aware, explainable cost model.

    Cost(r, w) =  wq * predicted_queue_delay      prefill work already waiting on w
                + wp * predicted_prefill_delay    r's own prefill on w (full prompt)
                + wd * predicted_decode_delay     r's decode time at w's batch size after joining
                + wi * imposed_interference       what r does to the requests already on w
                + wr * resource_risk              KV pressure (reservations / engine KV usage)
                - wk * expected_kv_reuse_benefit  prefill r skips thanks to w's cached prefix
    w* = argmin over eligible workers (hard constraints are applied before, never priced)

All terms are milliseconds, so weights are dimensionless and a profile is a readable trade-off.
The service model (prefill ms/token, TPOT by batch size) is measured in this lab and can be
re-fitted from the experience log by the learning pipeline (evolve.learn.service_fit).

Why "imposed interference": prefill is compute-bound and decode is bandwidth-bound. A long
prefill admitted next to 40 decoding sequences stalls all 40 for one step (Intelligent Router's
workload-mixing effect). Counting only r's own latency would happily pile prefills on the
worker with the shortest queue and blow up everyone else's TPOT.
"""
from __future__ import annotations

import random

from policies import BLOCK_CHARS, Policy, PrefixIndex, RequestCtx, Worker

# Profiles = validated weight sets. The adaptive controller and the bandit switch between
# these; they never invent new weights online (bounded adaptation).
PROFILES: dict[str, dict[str, float]] = {
    "LOAD_BALANCED":  {"wq": 1.0, "wp": 1.0, "wd": 1.0, "wi": 1.0, "wr": 1.0, "wk": 0.3},
    "KV_LOCALITY":    {"wq": 0.5, "wp": 1.0, "wd": 0.5, "wi": 0.5, "wr": 1.0, "wk": 1.0},
    "SLO_PRIORITY":   {"wq": 2.0, "wp": 1.0, "wd": 1.5, "wi": 1.5, "wr": 2.0, "wk": 0.5},
    "WORKLOAD_AWARE": {"wq": 1.0, "wp": 1.0, "wd": 1.0, "wi": 1.0, "wr": 1.0, "wk": 0.0},  # cache-blind
}

DEFAULT_SERVICE = {
    # measured in S2 on one RTX 5090 time-slice, Qwen3-1.7B BF16, vLLM 0.34
    "prefill_ms_fixed": 10.0,
    "prefill_ms_per_token": 0.025,
    "tpot_ms": {1: 3.0, 16: 9.0, 64: 10.0, 128: 15.0},
    "default_osl": 256,
    "kv_risk_knee": 0.8,         # reservation / capacity above this starts to cost
    "kv_risk_ms": 2000.0,        # cost at 100% of capacity
}


def tpot_at(curve: dict, n: float) -> float:
    ks = sorted(float(k) for k in curve)
    vals = {float(k): float(v) for k, v in curve.items()}
    if n <= ks[0]:
        return vals[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if n <= b:
            return vals[a] + (vals[b] - vals[a]) * (n - a) / (b - a)
    return vals[ks[-1]] * n / ks[-1]  # past the data: decode becomes bandwidth-bound, ~linear


class CostModel:
    def __init__(self, service: dict | None = None):
        self.service = {**DEFAULT_SERVICE, **(service or {})}
        self.osl_p50: dict[str, float] = {}     # task -> predicted median OSL (from the predictor artifact)
        self.kv_capacity: dict[str, int] = {}   # pool -> KV tokens per worker (from discovery)

    def osl_est(self, ctx: RequestCtx) -> float:
        return min(float(ctx.max_tokens), self.osl_p50.get(ctx.task, self.service["default_osl"]))

    def terms(self, ctx: RequestCtx, w: Worker, overlap_blocks: int) -> dict[str, float]:
        s = self.service
        per_tok = s["prefill_ms_per_token"]
        tok_per_block = max(1, ctx.prompt_tokens_est * BLOCK_CHARS // max(1, len(ctx.prompt_text)))
        cached = min(ctx.prompt_tokens_est, overlap_blocks * tok_per_block)
        # sequences in the batch: what the router has in flight, or what the engine reports if more
        n_dec = max(w.inflight, w.engine.get("running", 0))
        osl = self.osl_est(ctx)
        tpot_self = tpot_at(s["tpot_ms"], n_dec + 1)
        tpot_delta = tpot_self - tpot_at(s["tpot_ms"], max(1, n_dec))
        my_prefill = s["prefill_ms_fixed"] + per_tok * ctx.prompt_tokens_est
        cap = self.kv_capacity.get(w.pool, 0)
        if cap:
            frac = (w.reserved_kv + ctx.reserve_tokens) / cap
        else:
            frac = float(w.engine.get("kv_usage", 0.0))
        knee = s["kv_risk_knee"]
        risk = s["kv_risk_ms"] * max(0.0, frac - knee) / max(1e-9, 1 - knee)
        waiting = w.engine.get("waiting", 0)
        return {
            "queue": per_tok * w.prefill_pending + waiting * s["prefill_ms_fixed"] * 2,
            "prefill": my_prefill,
            "decode": tpot_self * osl,
            # my prefill stalls each decoding sequence once; my extra batch slot slows each of them
            "interference": (per_tok * (ctx.prompt_tokens_est - cached)) * min(n_dec, 64) / 8 + tpot_delta * osl * n_dec,
            "risk": risk,
            "reuse": per_tok * cached,
        }

    @staticmethod
    def combine(t: dict[str, float], wts: dict[str, float]) -> float:
        return (wts["wq"] * t["queue"] + wts["wp"] * t["prefill"] + wts["wd"] * t["decode"]
                + wts["wi"] * t["interference"] + wts["wr"] * t["risk"] - wts["wk"] * t["reuse"])


class CostPolicy(Policy):
    PROFILE_NAMES = PROFILES
    fallbacks: dict = {}   # non-cost arms the learned policy may pick (set by make_policies)

    """argmin of the cost model. `profile` is switched online by the adaptive controller or per
    request by the learned policy; `fixed_profile` pins it (the "workload" policy is the cache-blind
    workload-aware profile, the Stage 1 baseline for Stage 2)."""

    def __init__(self, index: PrefixIndex, name: str = "cost", fixed_profile: str | None = None,
                 model: CostModel | None = None):
        self.name = name
        self.index = index
        self.model = model or CostModel()
        self.profile = fixed_profile or "LOAD_BALANCED"
        self.fixed = fixed_profile is not None

    def pick(self, ctx: RequestCtx, cands: list[Worker], profile: str | None = None):
        prof = profile if (profile and not self.fixed) else self.profile
        wts = PROFILES[prof]
        best = None
        for w in cands:
            ov = self.index.overlap_blocks(ctx.block_hashes, w.id)
            t = self.model.terms(ctx, w, ov)
            c = self.model.combine(t, wts) + random.random() * 1e-3  # tie-break
            if best is None or c < best[0]:
                best = (c, w, t, ov)
        c, w, t, ov = best
        return w, {"overlap_blocks": ov, "profile": prof, "cost_ms": round(c, 2),
                   "terms": {k: round(v, 2) for k, v in t.items()}}
