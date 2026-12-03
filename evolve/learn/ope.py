"""Off-policy evaluation (lab 08, step 7): what would policy pi have earned on these logs?

    IPS    V = mean( pi(a_i|x_i) / mu(a_i|x_i) * r_i )
    SNIPS  V = sum(w_i r_i) / sum(w_i)                 (self-normalised, lower variance, small bias)
    DR     V = mean( q(x_i, pi) + w_i (r_i - q(x_i, a_i)) )   q = a reward model (direct method)

mu is the logged behaviour propensity; pi is the target policy's probability of the logged
action. Effective sample size ESS = (sum w)^2 / sum w^2 says how many logged rows actually
inform the estimate. Bootstrap gives a 90% interval. The evaluator refuses to give a verdict
when ESS is too small or when the logs are deterministic (mu = 1 for every row: no overlap
with any other policy), which is the honest answer in that case.
"""
from __future__ import annotations

import random
import statistics


def _weights(rows, target_prob):
    return [target_prob(r) / r["propensity"] for r in rows]


def estimate(rows: list[dict], target_prob, q=None, n_boot: int = 300, seed: int = 0, min_ess: float = 50.0) -> dict:
    """target_prob(row) -> pi(a_logged | x); q(row, arm) -> predicted reward (for DR), optional."""
    rows = [r for r in rows if r["reward"] is not None and r.get("propensity")]
    n = len(rows)
    if n == 0:
        return {"verdict": "no_data"}
    if all(r["propensity"] >= 0.999 for r in rows):
        return {"n": n, "verdict": "refuse_deterministic_logs",
                "why": "every logged action had propensity 1; only the logged policy itself can be evaluated"}

    def point(rs):
        w = _weights(rs, target_prob)
        rew = [r["reward"] for r in rs]
        ips = sum(wi * ri for wi, ri in zip(w, rew)) / len(rs)
        sw = sum(w)
        snips = sum(wi * ri for wi, ri in zip(w, rew)) / sw if sw > 0 else float("nan")
        dr = None
        if q is not None:
            dr = sum(r["pi_q"] + wi * (r["reward"] - q(r, r["arm"])) for r, wi in zip(rs, w)) / len(rs)
        return ips, snips, dr, w

    if q is not None:
        for r in rows:
            r["pi_q"] = sum(p * q(r, a) for a, p in r["pi_dist"].items())
    ips, snips, dr, w = point(rows)
    ess = (sum(w) ** 2) / sum(x * x for x in w) if any(w) else 0.0
    rng = random.Random(seed)
    boots = {"ips": [], "snips": [], "dr": []}
    for _ in range(n_boot):
        rs = [rows[rng.randrange(n)] for _ in range(n)]
        b = point(rs)
        boots["ips"].append(b[0])
        boots["snips"].append(b[1])
        if b[2] is not None:
            boots["dr"].append(b[2])

    def ci(xs):
        xs = sorted(x for x in xs if x == x)
        return [round(xs[int(0.05 * (len(xs) - 1))], 4), round(xs[int(0.95 * (len(xs) - 1))], 4)] if xs else None

    out = {"n": n, "ess": round(ess, 1), "ips": round(ips, 4), "ips_ci90": ci(boots["ips"]),
           "snips": round(snips, 4), "snips_ci90": ci(boots["snips"]), "max_weight": round(max(w), 2),
           "logged_value": round(statistics.mean(r["reward"] for r in rows), 4)}
    if dr is not None:
        out.update({"dr": round(dr, 4), "dr_ci90": ci(boots["dr"])})
    out["verdict"] = "ok" if ess >= min_ess else "refuse_low_ess"
    return out


def deterministic_target(choose):
    """pi = a deterministic policy choose(row) -> arm. Returns (target_prob, attach) helpers."""
    def target_prob(r):
        return 1.0 if choose(r) == r["arm"] else 0.0

    def attach(rows, arms):
        for r in rows:
            c = choose(r)
            r["pi_dist"] = {a: (1.0 if a == c else 0.0) for a in arms}
    return target_prob, attach
