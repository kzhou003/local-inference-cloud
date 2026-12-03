"""Stage 7: a calibrated output-length (OSL) predictor, per task type.

The router reserves KV = prompt + q_p(OSL | task). A point estimate (the mean) under-reserves
half the time; the ceiling (max_tokens) over-reserves almost always. A quantile is the knob
between the two, so what matters is calibration: does q_p cover p of the requests it is used
for? That is measured on a later, held-out time slice, not on the training data.

Model: empirical quantiles per task with shrinkage toward the pooled distribution when a task
has few samples (n0 pseudo-observations). Deliberately simple; the interface (fit -> table,
coverage, pinball loss) is what a gradient-boosted or neural quantile model would plug into.
"""
from __future__ import annotations

import math

QS = {"p50": 0.50, "p90": 0.90, "p95": 0.95, "p99": 0.99}


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


def pinball(y: float, qhat: float, q: float) -> float:
    d = y - qhat
    return max(q * d, (q - 1) * d)


def fit(rows: list[dict], n0: int = 10) -> dict:
    """rows: transitions with task and osl (labels). Returns {task: {p50, p90, p95, p99, n}} + '*'."""
    by: dict[str, list[float]] = {}
    for r in rows:
        if r.get("osl") is not None and r.get("status") == "200":
            by.setdefault(r["task"], []).append(float(r["osl"]))
    pooled = [y for ys in by.values() for y in ys]
    table = {"*": {k: round(quantile(pooled, q), 1) for k, q in QS.items()} | {"n": len(pooled)}} if pooled else {}
    for t, ys in by.items():
        w = len(ys) / (len(ys) + n0)  # shrink small tasks toward the pooled quantile
        table[t] = {k: round(w * quantile(ys, q) + (1 - w) * table["*"][k], 1) for k, q in QS.items()} | {"n": len(ys)}
    return table


def evaluate(table: dict, rows: list[dict]) -> dict:
    """Coverage (share of y <= q_p) and mean pinball loss per quantile, per task and overall."""
    rep: dict = {}
    for t in sorted({r["task"] for r in rows if r.get("osl") is not None} | {"*"}):
        ys = [(r["task"], float(r["osl"])) for r in rows if r.get("osl") is not None and r.get("status") == "200"
              and (t == "*" or r["task"] == t)]
        if not ys:
            continue
        rep[t] = {"n": len(ys)}
        for k, q in QS.items():
            qh = [table.get(task, table.get("*", {})).get(k, float("nan")) for task, _ in ys]
            cov = sum(1 for (task, y), h in zip(ys, qh) if y <= h) / len(ys)
            loss = sum(pinball(y, h, q) for (task, y), h in zip(ys, qh)) / len(ys)
            rep[t][k] = {"coverage": round(cov, 3), "target": q, "pinball": round(loss, 2),
                         "calibration_error": round(cov - q, 3)}
    return rep
