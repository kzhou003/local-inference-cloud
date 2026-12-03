"""Simulator invariants, the router's decision core, and a sim -> dataset -> gate run."""
import json
import random

import evolve  # noqa: F401
from evolve.data import episodes, validate
from evolve.sim.engine import Simulation, SimWorker, make_trace, summarize
from loadgen import WORKLOADS

import app
from costmodel import CostModel, CostPolicy
from decide import Decider
from policies import PrefixIndex, RequestCtx, Worker, block_hashes


def cfg(**kw):
    c = json.loads(json.dumps(app.DEFAULT_CONFIG))
    for k, v in kw.items():
        if isinstance(v, dict):
            c[k].update(v)
        else:
            c[k] = v
    return c


def ctx(text="x" * 2000, max_tokens=256, task="chat"):
    return RequestCtx(prompt_text=text, prompt_tokens_est=len(text) // 4, max_tokens=max_tokens, session=None,
                      block_hashes=block_hashes(text), task=task)


# ------------------------------------------------------------------ decision core
def test_reservation_filter_and_reason():
    d = Decider(cfg(reservation={"mode": "quantile", "quantile": "p90", "table": {"chat": {"p50": 100, "p90": 300}},
                                 "capacity_tokens": {"interactive": 2000}}))
    c = ctx()
    c.reserve_tokens = d.reserve_for(c)
    assert c.reserve_tokens == 500 + 256  # min(ceiling, q90)=256 since ceiling is smaller
    w0 = Worker("w0", "", "interactive", reserved_kv=1500)
    w1 = Worker("w1", "", "interactive", reserved_kv=0)
    cands, filt = d.filter([w0, w1], c, "interactive", set(), now=0)
    assert [w.id for w in cands] == ["w1"] and filt == [{"id": "w0", "reason": "kv_reservation"}]
    w1.reserved_kv = 3000  # an over-budget worker with work still admits nothing more...
    assert d.filter([w1], c, "interactive", set(), now=0)[0] == []
    w1.reserved_kv = 0     # ...but an empty worker always admits one request, however large
    big = ctx(text="y" * 40000)
    big.reserve_tokens = d.reserve_for(big)
    assert d.filter([w1], big, "interactive", set(), now=0)[0] == [w1]


def test_ceiling_mode_reserves_more_than_quantile():
    q = Decider(cfg(reservation={"mode": "quantile", "table": {"*": {"p90": 120}}, "capacity_tokens": {"interactive": 9999}}))
    c = Decider(cfg(reservation={"mode": "ceiling", "capacity_tokens": {"interactive": 9999}}))
    x = ctx(max_tokens=1024)
    assert c.reserve_for(x) - q.reserve_for(x) == 1024 - 120


def test_cost_model_prefers_cache_when_idle_and_load_when_congested():
    idx = PrefixIndex()
    text = "s" * 8000 + "tail"
    c = ctx(text=text)
    a, b = Worker("a", "", "interactive"), Worker("b", "", "interactive")
    idx.record(c.block_hashes, "a")
    pol = CostPolicy(idx, model=CostModel())
    assert pol.pick(c, [a, b], profile="KV_LOCALITY")[0].id == "a"
    a.inflight, a.prefill_pending, a.engine = 60, 20000, {"running": 60, "waiting": 12}
    assert pol.pick(c, [a, b], profile="LOAD_BALANCED")[0].id == "b"
    w, info = pol.pick(c, [a, b], profile="LOAD_BALANCED")
    assert set(info["terms"]) == {"queue", "prefill", "decode", "interference", "risk", "reuse"}


def test_interference_term_keeps_long_prefills_off_busy_decoders():
    pol = CostPolicy(PrefixIndex(), model=CostModel())
    long = ctx(text="z" * 24000, max_tokens=16, task="summarize")
    busy = Worker("busy", "", "interactive", inflight=40, engine={"running": 40})
    calm = Worker("calm", "", "interactive", inflight=30, engine={"running": 30})
    _, ib = pol.pick(long, [busy], profile="WORKLOAD_AWARE")
    _, ic = pol.pick(long, [calm], profile="WORKLOAD_AWARE")
    assert ib["terms"]["interference"] > ic["terms"]["interference"]


# ------------------------------------------------------------------ simulator
def test_sim_conserves_requests_and_kv():
    tr = make_trace(WORKLOADS["MIX"], 10, 20, seed=2)
    s = Simulation(cfg(policy="least"))
    orig = SimWorker.step

    def checked(self, now):
        out = orig(self, now)
        assert sum(r.blocks for r in self.running) == self.used <= self.total_blocks
        return out
    SimWorker.step = checked
    try:
        s.run(tr)
    finally:
        SimWorker.step = orig
    assert all(r.status == "200" for r in tr)
    assert all(r.t_first >= r.arrival and r.t_end >= r.t_first for r in tr)
    assert all(w.inflight == 0 and w.reserved_kv == 0 and w.prefill_pending == 0 and w.decode_active == 0
               for w in s.views.values())


def test_sim_reservation_trades_preemptions_for_queueing():
    """Small KV, long outputs: without reservation the engines preempt; with a p95 reservation
    the router holds requests back instead."""
    def run(res):
        tr = make_trace(WORKLOADS["MIX"], 14, 40, seed=5)
        s = Simulation(cfg(policy="least", reservation=res), kv_tokens=8192, max_num_seqs=64)
        s.run(tr)
        return summarize(tr, s)
    off = run({"mode": "off"})
    q = run({"mode": "quantile", "quantile": "p95", "capacity_tokens": {"interactive": 8192},
             "table": {"chat": {"p95": 330}, "summarize": {"p95": 360}, "code": {"p95": 1030}, "extract": {"p95": 90}}})
    assert off["preemptions"] > 20
    assert q["preemptions"] < off["preemptions"] / 4


def test_sim_logs_pass_the_dataset_gate():
    log = []
    tr = make_trace(WORKLOADS["MIX"], 8, 60, seed=3)
    s = Simulation(cfg(policy="learned"), log=log, seed=3)
    s.run(tr)
    exp = {"decision": [r for r in log if r["type"] == "decision"], "outcome": [r for r in log if r["type"] == "outcome"], "control": []}
    ds = episodes.build(exp)
    rep = validate.validate(ds, min_cell=5)
    assert rep["ok"], rep
    assert rep["ope_allowed"] and abs(ds["rows"][0]["propensity"] - 1 / 4) < 1e-3
    osl = {r["request_id"]: r["osl"] for r in ds["rows"]}
    assert all(osl[str(r.rid)] == r.osl for r in tr)
