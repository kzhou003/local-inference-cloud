"""Small continuous-improvement fits that need no model training framework.

  isl_chars_per_token   the router estimates prompt tokens as chars / k without a tokenizer;
                        k is re-fitted from the engine's real prompt_tokens in outcome rows
  service_model         prefill ms per token and TPOT by batch size, re-fitted from outcomes,
                        so the cost model's milliseconds stay true after an engine upgrade
"""
from __future__ import annotations

import statistics


def isl_ratio(rows: list[dict], current: float) -> dict:
    pairs = [(r["isl_est"] * current, r["prompt_tokens"]) for r in rows if r.get("prompt_tokens")]
    if len(pairs) < 50:
        return {"ok": False, "why": f"only {len(pairs)} rows with prompt_tokens"}
    chars = [c for c, _ in pairs]
    toks = [t for _, t in pairs]
    k = sum(chars) / sum(toks)
    errs_before = [abs(c / current - t) / t for c, t in pairs]
    errs_after = [abs(c / k - t) / t for c, t in pairs]
    return {"ok": True, "chars_per_token": round(k, 3), "previous": current,
            "mape_before": round(statistics.mean(errs_before), 3), "mape_after": round(statistics.mean(errs_after), 3), "n": len(pairs)}


BINS = [(1, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256)]


def service_fit(rows: list[dict], min_bin: int = 15) -> dict:
    """TPOT(batch) and prefill cost from logged outcomes.

    Batch size at decision time = max(router in-flight, engine running) on the chosen worker,
    +1 for the request itself. TPOT per bin = median of the requests that saw that batch.
    Prefill ms/token = 25th percentile of TTFT / uncached prompt tokens on long prompts that did
    not queue: the low quantile keeps waiting time out of the estimate.
    The fitted curve is forced to be non-decreasing (more sequences never decode faster)."""
    by: dict[tuple, list[float]] = {}
    for r in rows:
        st = r.get("chosen_state") or {}
        if r.get("tpot") is None or r.get("status") != "200" or (r.get("osl") or 0) < 8:
            continue
        n = max(st.get("inflight") or 0, st.get("running") or 0) + 1
        for b in BINS:
            if b[0] <= n <= b[1]:
                by.setdefault(b, []).append(r["tpot"] * 1000)
    curve = {}
    for b in BINS:
        xs = sorted(by.get(b, []))
        if len(xs) >= min_bin:
            curve[int(round((b[0] + b[1]) / 2))] = round(xs[len(xs) // 2], 2)
    last = 0.0
    for k in sorted(curve):
        curve[k] = max(curve[k], last)
        last = curve[k]
    pre = sorted(r["ttft"] * 1000 / r["prompt_tokens"] for r in rows
                 if r.get("ttft") and r.get("prompt_tokens", 0) and r["prompt_tokens"] >= 2000 and r.get("status") == "200")
    out = {"ok": len(curve) >= 2, "tpot_ms": curve, "bins": {f"{b[0]}-{b[1]}": len(by.get(b, [])) for b in BINS}}
    if len(pre) >= 20:
        out["prefill_ms_per_token"] = round(pre[len(pre) // 4], 4)
    return out
