#!/usr/bin/env python3
"""E10: simulator studies (CPU only, seconds).

  A) OPE vs ground truth. Log a uniform-exploration run, train the bandit, estimate the greedy
     policy (and fixed arms) off-policy, then re-simulate the SAME trace with each policy acting
     and compare. On real hardware the counterfactual is unknowable; here it is one more run.
  B) Pareto sweep of two cost-model weights (cache reuse wk x interference wi) on 4 independent
     simulated GPUs: goodput vs TTFT p99.

  .venv/bin/python experiments/e10_sim.py [--quick]
"""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "router"), os.path.join(ROOT, "loadgen")]

import evolve  # noqa: E402,F401
import app  # noqa: E402
from costmodel import PROFILES  # noqa: E402
from evolve.data import episodes, validate  # noqa: E402
from evolve.learn import bandit, ope  # noqa: E402
from evolve.sim.engine import Simulation, make_trace, summarize  # noqa: E402
from loadgen import WORKLOADS  # noqa: E402


def cfg(**kw):
    c = json.loads(json.dumps(app.DEFAULT_CONFIG))
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)
        else:
            c[k] = v
    return c


def mixed_trace(seed, dur, pd_rate, hot_rate):
    a = make_trace(WORKLOADS["PD"], pd_rate, dur, seed=seed)
    b = make_trace(WORKLOADS["HOTMIX"], hot_rate, dur, seed=seed + 1)
    tr = sorted(a + b, key=lambda r: r.arrival)
    for i, r in enumerate(tr):
        r.rid = i
    return tr


def run(c, trace_args, n_workers, log=None, seed=0):
    tr = mixed_trace(*trace_args)
    s = Simulation(c, n_workers=n_workers, log=log, seed=seed)
    s.run(tr)
    return tr, s


def value(tr, slo_ttft=1.0, slo_tpot=0.05):
    rs = []
    for r in tr:
        if r.status != "200":
            rs.append(-1.0)
            continue
        ttft = r.t_first - r.arrival
        tpot = (r.t_end - r.t_first) / max(1, r.osl - 1)
        rs.append(episodes.reward_v1(ttft <= slo_ttft and tpot <= slo_tpot, False, ttft, slo_ttft))
    return statistics.mean(rs)


def part_a(quick):
    dur = 120 if quick else 300
    targs = (11, dur, 3.6, 9)
    log = []
    run(cfg(policy="learned"), targs, 2, log=log, seed=1)
    exp = {"decision": [x for x in log if x["type"] == "decision"], "outcome": [x for x in log if x["type"] == "outcome"], "control": []}
    ds = episodes.build(exp)
    rep = validate.validate(ds)
    split = episodes.split_chronological(ds["rows"])
    art = bandit.fit(split["train"] + split["val"], version="sim", epsilon=0.0)
    q = lambda r, a: bandit.predict(art, r["x"])[a]  # noqa: E731
    out = {"gate_ok": rep["ok"], "logged_uniform_value": round(statistics.mean(r["reward"] for r in ds["rows"]), 4), "rows": []}
    test = split["test"]
    t0 = min(r["decision_ts"] for r in test)
    cands = {"greedy bandit": lambda r: bandit.greedy(art, r["x"])}
    for arm in art["arms"]:
        cands[arm] = (lambda a: (lambda r: a))(arm)
    for name, choose in cands.items():
        tp, attach = ope.deterministic_target(choose)
        attach(test, art["arms"])
        est = ope.estimate(test, tp, q=q)
        if name == "greedy bandit":
            c = cfg(policy="learned", learned={"production": art})
        elif name in PROFILES:
            c = cfg(policy="cost", profile=name)
        else:
            c = cfg(policy=name)
        tr, _ = run(c, targs, 2, seed=1)
        truth_all = value(tr)
        truth_test = value([r for r in tr if r.arrival >= t0])
        out["rows"].append({"policy": name, "ope_dr": est.get("dr"), "ope_ci90": est.get("dr_ci90"), "ess": est.get("ess"),
                            "truth_test_window": round(truth_test, 4), "truth_whole_run": round(truth_all, 4)})
    return out


def part_b(quick):
    dur = 90 if quick else 180
    rows = []
    for wk in (0.0, 0.5, 1.0, 2.0):
        for wi in (0.0, 0.5, 1.0, 2.0):
            PROFILES["SWEEP"] = {"wq": 1.0, "wp": 1.0, "wd": 1.0, "wi": wi, "wr": 1.0, "wk": wk}
            tr, s = run(cfg(policy="cost", profile="SWEEP"), (21, dur, 7.5, 24), 4, seed=2)
            m = summarize(tr, s)
            rows.append({"wk": wk, "wi": wi, **{k: m[k] for k in ("goodput_rps", "slo_attainment", "ttft_p99", "tpot_p99", "prefix_hit_rate", "preemptions")}})
    for pol in ("rr", "least", "prefix", "cache_load"):
        tr, s = run(cfg(policy=pol), (21, dur, 7.5, 24), 4, seed=2)
        m = summarize(tr, s)
        rows.append({"policy": pol, **{k: m[k] for k in ("goodput_rps", "slo_attainment", "ttft_p99", "tpot_p99", "prefix_hit_rate", "preemptions")}})
    PROFILES.pop("SWEEP", None)
    return rows


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    a = part_a(quick)
    print(json.dumps(a, indent=1))
    b = part_b(quick)
    for r in b:
        print(json.dumps(r))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump({"ope_vs_truth": a, "pareto": b}, open(os.path.join(ROOT, "results", "e10_sim.json"), "w"), indent=1)
