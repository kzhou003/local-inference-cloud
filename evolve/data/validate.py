"""Dataset gate (lab 08, step 5): checks that run before any training.

Hard gates (fail = no training):     join coverage, temporal leakage, forbidden features,
                                      action validity, reward integrity, duplicate outcomes
Soft gates (reported, restrict use):  propensity (deterministic logs => no IPS/DR OPE),
                                      coverage per (task, arm), censoring, safety labels
"""
from __future__ import annotations

from evolve.data.episodes import REWARD_VERSION, finite

# Anything known only after the request finished. If one of these shows up as a feature name,
# the model would learn from the future.
FORBIDDEN_FEATURES = {"osl", "completion_tokens", "ttft", "tpot", "e2e", "sim_osl", "osl_actual", "reward", "status"}


def validate(ds: dict, min_join: float = 0.98, min_cell: int = 20) -> dict:
    rows = ds["rows"]
    n = len(rows)
    rep: dict = {"rows": n, "safety_rows": len(ds["safety"]), "gates": {}}
    g = rep["gates"]

    matched = sum(1 for r in rows if r["status"] is not None)
    g["join_coverage"] = {"value": round(matched / n, 4) if n else 0.0, "min": min_join,
                          "ok": n > 0 and matched / n >= min_join, "hard": True,
                          "orphan_outcomes": ds["orphan_outcomes"]}
    leaks = [r["request_id"] for r in rows if r["feature_max_ts"] > r["decision_ts"] + 1e-6]
    g["temporal_leakage"] = {"value": len(leaks), "ok": not leaks, "hard": True, "examples": leaks[:3]}
    names = set().union(*(r["x"].keys() for r in rows)) if rows else set()
    bad = sorted(names & FORBIDDEN_FEATURES)
    g["forbidden_features"] = {"value": bad, "ok": not bad, "hard": True}
    invalid = [r["request_id"] for r in rows
               if r["worker"] not in r["candidates"] or (r["dist"] and r["dist"].get(r["arm"], 0) <= 0)]
    g["action_validity"] = {"value": len(invalid), "ok": not invalid, "hard": True, "examples": invalid[:3]}
    trained = [r for r in rows if not r["censored"]]
    bad_r = [r for r in trained if not finite(r["reward"]) or not -2.0 <= r["reward"] <= 1.0]
    versions = {r["reward_version"] for r in rows}
    g["reward_integrity"] = {"value": len(bad_r), "versions": sorted(versions),
                             "ok": not bad_r and versions <= {REWARD_VERSION}, "hard": True}
    g["duplicate_outcomes"] = {"value": ds["duplicate_outcomes"], "ok": ds["duplicate_outcomes"] == 0, "hard": True}

    props = [r["propensity"] for r in rows]
    missing = sum(1 for p in props if p is None or p <= 0)
    deterministic = sum(1 for p in props if p == 1.0)
    g["propensity"] = {"missing": missing, "deterministic_share": round(deterministic / n, 3) if n else 0.0,
                       "ok": missing == 0 and (n == 0 or deterministic / n < 0.5), "hard": False,
                       "note": "OPE (IPS/SNIPS/DR) needs stochastic logs; deterministic rows support only the direct method"}
    cells: dict[str, int] = {}
    for r in trained:
        k = f"{r['task']}|{r['arm']}"
        cells[k] = cells.get(k, 0) + 1
    tasks = sorted({r["task"] for r in rows})
    arms = sorted({a for r in rows for a in (r["dist"] or {r["arm"]: 1})})
    blind = [f"{t}|{a}" for t in tasks for a in arms if cells.get(f"{t}|{a}", 0) < min_cell]
    g["coverage"] = {"cells": cells, "blind_spots": blind, "ok": not blind, "hard": False, "min_cell": min_cell}
    cens = sum(1 for r in rows if r["censored"])
    g["censoring"] = {"value": cens, "share": round(cens / n, 3) if n else 0.0, "ok": n == 0 or cens / n < 0.1, "hard": False}
    g["safety_labels"] = {"failed": sum(r["failed"] for r in rows), "severe_miss": sum(r["severe_miss"] for r in rows),
                          "rejected": len(ds["safety"]), "ok": True, "hard": False}
    rep["ok"] = all(v["ok"] for v in g.values() if v.get("hard"))
    rep["ope_allowed"] = g["propensity"]["missing"] == 0 and g["propensity"]["deterministic_share"] < 1.0
    return rep
