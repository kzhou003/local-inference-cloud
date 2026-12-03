"""Unit tests for the slow loops: contract, analyzers, data gate, learning, OPE, registry,
controller, planner, reconciler helpers. All CPU, all deterministic."""
import copy
import json
import math
import os
import random

import pytest
import yaml

import evolve  # noqa: F401
from evolve import contract, planner, reconcile
from evolve.analyzers import model, traffic
from evolve.controllers.adaptive import AdaptiveController
from evolve.data import episodes, validate
from evolve.learn import bandit, calibrate, ope, predictor
from evolve.registry import IllegalTransition, Registry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QWEN3_17B = {"architectures": ["Qwen3ForCausalLM"], "head_dim": 128, "hidden_size": 2048, "max_position_embeddings": 40960,
             "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
             "torch_dtype": "bfloat16", "vocab_size": 151936, "use_sliding_window": False, "sliding_window": None}


# ------------------------------------------------------------------ contract + model analyzer
def test_contract_roundtrip_and_tamper():
    d = contract.envelope("x", "e", {"a": 1}, {"b": 2}, {"b": {"kind": "derived", "score": 1}}, ["file:x"])
    assert contract.validate(d) == []
    d2 = copy.deepcopy(d)
    d2["facts"]["a"] = 2
    assert "revision does not match facts + derived_features" in contract.validate(d2)
    d3 = contract.envelope("x", "e", {"a": 1}, {"b": 2}, {}, ["file:x"])
    assert any("no confidence" in e for e in contract.validate(d3))


def test_revision_ignores_observations():
    a = contract.envelope("x", "e", {"a": 1}, {}, {}, ["e"], observations={"mem": 1})
    b = contract.envelope("x", "e", {"a": 1}, {}, {}, ["e"], observations={"mem": 2})
    assert a["revision"] == b["revision"]


def test_model_analyzer_kv_bytes(tmp_path):
    snap = tmp_path / "models--Qwen--Qwen3-1.7B" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(QWEN3_17B))
    (snap / "model.safetensors").write_bytes(b"\0" * 1000)
    docs = model.discover(str(tmp_path))
    assert len(docs) == 1
    d = docs[0]
    assert contract.validate(d) == []
    assert d["derived_features"]["kv_bytes_per_token"] == 2 * 28 * 8 * 128 * 2 == 114688
    # vLLM measured 23,360 tokens in 2560 MiB on the lab GPU (block-rounded): prediction within 0.3%
    pred = 2560 * 2**20 // 114688
    assert abs(23360 / pred - 1) < 0.003
    assert d["derived_features"]["quality"] == "NOT_EVALUATED"


# ------------------------------------------------------------------ registry
def test_registry_state_machine(tmp_path):
    r = Registry(str(tmp_path))
    r.put("bandit", "b0001", {"w": 1}, "PLAN_GENERATED", "test")
    r.transition("bandit", "b0001", "VALIDATED", "test")
    with pytest.raises(IllegalTransition):
        r.transition("bandit", "b0001", "PROMOTED_TYPO" if False else "DISCOVERED", "test")
    r.transition("bandit", "b0001", "CANARY", "test")
    r.transition("bandit", "b0001", "PROMOTED", "test")
    r.put("bandit", "b0002", {"w": 2}, "PLAN_GENERATED", "test")
    for s in ("VALIDATED", "CANARY", "PROMOTED"):
        r.transition("bandit", "b0002", s, "test")
    assert r.status("bandit", "b0001")["state"] == "SUPERSEDED"
    assert r.current("bandit") == "b0002"
    assert [e["to"] for e in r.history("bandit")][-2:] == ["SUPERSEDED", "PROMOTED"] or "SUPERSEDED" in [e["to"] for e in r.history()]
    with pytest.raises(IllegalTransition):
        r.transition("bandit", "b0001", "PROMOTED", "test")  # terminal


# ------------------------------------------------------------------ adaptive controller
def sig(queued=0, pre=0.0, hit=0.0, rps=10.0):
    return {"queued": queued, "preempt_rps": pre, "prefix_hit": hit, "arrival_rps": rps, "kv_usage": 0.5}


def test_controller_enters_overload_immediately_and_leaves_with_dwell():
    c = AdaptiveController()
    act = c.step(sig(queued=40), now=0)
    assert act and act["to"] == "OVERLOAD" and act["change"]["admission"]["max_queue"] == 64
    assert c.step(sig(queued=10), now=5) is None          # 10 > exit threshold 4: stays
    assert c.step(sig(queued=1), now=10) is None          # dwell starts
    assert c.step(sig(queued=1), now=15) is None
    act = c.step(sig(queued=1), now=25)
    assert act and act["to"] == "NORMAL"


def test_controller_hysteresis_prevents_flapping():
    c = AdaptiveController()
    changes = 0
    for i in range(200):  # prefix hit rate wobbling around 0.5, between exit 0.4 and enter 0.6
        if c.step(sig(hit=0.5 + 0.08 * math.sin(i)), now=i * 5):
            changes += 1
    assert changes == 0
    c2 = AdaptiveController()
    flips = sum(1 for i in range(120) if c2.step(sig(hit=0.9 if (i // 2) % 2 else 0.1), now=i * 5))
    assert flips <= 6  # max_changes per 10 minutes caps a pathological signal


def test_controller_respects_learned_policy_ownership():
    c = AdaptiveController()
    act = c.step(sig(queued=40), now=0, manage_profile=False)
    assert "profile" not in act["change"] and "admission" in act["change"]


# ------------------------------------------------------------------ dataset gate
def mk_exp(n=200, leak=False, bad_action=False, deterministic=False, seed=0):
    rng = random.Random(seed)
    dec, out = [], []
    for i in range(n):
        arm = rng.choice(["LOAD_BALANCED", "KV_LOCALITY", "SLO_PRIORITY"])
        dist = {"LOAD_BALANCED": 1.0} if deterministic else {a: 1 / 3 for a in ["LOAD_BALANCED", "KV_LOCALITY", "SLO_PRIORITY"]}
        if deterministic:
            arm = "LOAD_BALANCED"
        x = {"bias": 1.0, "isl_k": rng.random()}
        if leak:
            x["osl"] = 100
        dec.append({"type": "decision", "request_id": f"r{i}", "attempt": 0, "decision_ts": 1000 + i, "feature_max_ts": 999 + i,
                    "request": {"isl_est": 100, "ceiling": 256, "task": rng.choice(["chat", "code"]), "blocks": 1},
                    "candidates": [{"id": "w0"}, {"id": "w1"}], "action": {"worker": "w9" if bad_action and i == 3 else "w0", "arm": arm},
                    "dist": dist, "propensity": dist[arm], "x": x, "draw": "prod"})
        out.append({"type": "outcome", "request_id": f"r{i}", "attempt": 0, "status": "200", "ttft_s": 0.1, "queue_s": 0.0,
                    "tpot_s": 0.01, "completion_tokens": 50})
    dec.append({"type": "decision", "request_id": "rej", "attempt": 0, "decision_ts": 2000, "request": {"task": "chat", "isl_est": 1, "ceiling": 1},
                "action": None, "reject_reason": "queue_full"})
    out.append({"type": "outcome", "request_id": "rej", "attempt": 0, "status": 429})
    return {"decision": dec, "outcome": out, "control": []}


def test_dataset_gate_passes_clean_data_and_keeps_rejections():
    ds = episodes.build(mk_exp())
    rep = validate.validate(ds, min_cell=5)
    assert rep["ok"] and rep["ope_allowed"] and rep["safety_rows"] == 1


def test_dataset_gate_catches_leakage_and_invalid_actions():
    assert not validate.validate(episodes.build(mk_exp(leak=True)))["gates"]["forbidden_features"]["ok"]
    rep = validate.validate(episodes.build(mk_exp(bad_action=True)))
    assert not rep["gates"]["action_validity"]["ok"] and not rep["ok"]
    exp = mk_exp()
    exp["decision"][5]["feature_max_ts"] = exp["decision"][5]["decision_ts"] + 3
    assert not validate.validate(episodes.build(exp))["gates"]["temporal_leakage"]["ok"]


def test_deterministic_logs_forbid_ope():
    ds = episodes.build(mk_exp(deterministic=True))
    rep = validate.validate(ds)
    assert not rep["ope_allowed"]
    tp, attach = ope.deterministic_target(lambda r: "KV_LOCALITY")
    assert ope.estimate(ds["rows"], tp)["verdict"] == "refuse_deterministic_logs"


def test_censored_client_cancel_not_trained_on():
    exp = mk_exp(n=10)
    exp["outcome"][0]["status"] = "client_cancel"
    ds = episodes.build(exp)
    r0 = [r for r in ds["rows"] if r["request_id"] == "r0"][0]
    assert r0["censored"] and r0["reward"] is None


def test_chronological_split_has_gaps():
    rows = [{"decision_ts": float(i), "request_id": str(i)} for i in range(100)]
    s = episodes.split_chronological(rows, gap_s=4)
    assert max(r["decision_ts"] for r in s["train"]) < min(r["decision_ts"] for r in s["val"]) - 3
    assert max(r["decision_ts"] for r in s["val"]) < min(r["decision_ts"] for r in s["test"]) - 3


# ------------------------------------------------------------------ learning + OPE
def synthetic_bandit(n=3000, seed=1):
    """Context x1 in [0,1]: arm A is best when x1 < 0.5, arm B otherwise. Uniform logging."""
    rng = random.Random(seed)
    arms = ["LOAD_BALANCED", "KV_LOCALITY", "SLO_PRIORITY"]
    rows = []
    for i in range(n):
        x1 = rng.random()
        a = rng.choice(arms)
        mean = {"LOAD_BALANCED": 0.8 if x1 < 0.5 else 0.2, "KV_LOCALITY": 0.2 if x1 < 0.5 else 0.8, "SLO_PRIORITY": 0.4}[a]
        rows.append({"x": {"bias": 1.0, "best_overlap": x1}, "arm": a, "propensity": 1 / 3, "reward": mean + rng.gauss(0, 0.1),
                     "task": "chat", "osl": None, "status": "200"})
    return rows, arms


def oracle_value(choose, n=20000, seed=9):
    rng = random.Random(seed)
    tot = 0.0
    for _ in range(n):
        x1 = rng.random()
        a = choose({"x": {"bias": 1.0, "best_overlap": x1}})
        tot += {"LOAD_BALANCED": 0.8 if x1 < 0.5 else 0.2, "KV_LOCALITY": 0.2 if x1 < 0.5 else 0.8, "SLO_PRIORITY": 0.4}[a]
    return tot / n


def test_bandit_learns_the_context_split_and_ope_covers_truth():
    rows, arms = synthetic_bandit()
    feats = ["bias", "best_overlap"]
    # a linear model needs a feature that separates: add the interaction the router would log
    for r in rows:
        r["x"]["low"] = 1.0 if r["x"]["best_overlap"] < 0.5 else 0.0
    art = bandit.fit(rows[:2000], arms=arms, features=feats + ["low"])
    assert bandit.greedy(art, {"bias": 1, "best_overlap": 0.1, "low": 1}) == "LOAD_BALANCED"
    assert bandit.greedy(art, {"bias": 1, "best_overlap": 0.9, "low": 0}) == "KV_LOCALITY"
    test = rows[2000:]
    choose = lambda r: bandit.greedy(art, r["x"])  # noqa: E731
    tp, attach = ope.deterministic_target(choose)
    attach(test, arms)
    est = ope.estimate(test, tp, q=lambda r, a: bandit.predict(art, r["x"])[a])
    truth = oracle_value(lambda r: bandit.greedy(art, {**r["x"], "low": 1.0 if r["x"]["best_overlap"] < 0.5 else 0.0}))
    assert est["verdict"] == "ok" and est["ess"] > 200
    assert est["dr_ci90"][0] - 0.02 <= truth <= est["dr_ci90"][1] + 0.02
    assert est["snips_ci90"][0] - 0.02 <= truth <= est["snips_ci90"][1] + 0.02
    assert truth > 0.75 and est["logged_value"] < 0.55  # learned policy beats uniform logging


def test_ope_refuses_low_ess():
    rows, arms = synthetic_bandit(n=60)
    tp, attach = ope.deterministic_target(lambda r: "SLO_PRIORITY")
    attach(rows, arms)
    assert ope.estimate(rows, tp, min_ess=50)["verdict"] == "refuse_low_ess"


def test_osl_predictor_is_calibrated_on_held_out_data():
    rng = random.Random(3)
    mk = lambda n: [{"task": t, "osl": int(m * math.exp(0.6 * rng.gauss(0, 1))), "status": "200"}  # noqa: E731
                    for t, m in (("chat", 120), ("code", 450)) for _ in range(n)]
    table = predictor.fit(mk(800))
    ev = predictor.evaluate(table, mk(800))
    for t in ("chat", "code", "*"):
        assert abs(ev[t]["p90"]["coverage"] - 0.9) < 0.04
        assert abs(ev[t]["p50"]["coverage"] - 0.5) < 0.05
    assert table["code"]["p90"] > 2.5 * table["chat"]["p90"]


def test_isl_calibration():
    rows = [{"isl_est": 1000, "prompt_tokens": 730} for _ in range(60)]
    cal = calibrate.isl_ratio(rows, 4.0)
    assert cal["ok"] and abs(cal["chars_per_token"] - 4000 / 730) < 1e-3 and cal["mape_after"] < cal["mape_before"]


# ------------------------------------------------------------------ traffic analyzer
def test_traffic_change_points():
    dec = []
    t = 0.0
    rng = random.Random(0)
    for i in range(600):
        t += rng.expovariate(5 if t < 60 else 20)
        dec.append({"request_id": str(i), "attempt": 0, "decision_ts": t, "action": {"worker": "w"},
                    "request": {"task": "chat" if t < 60 else "code", "isl_est": 100, "blocks": 1}, "candidates": []})
    doc, timeline, alerts = traffic.analyze({"decision": dec, "outcome": []}, width_s=10)
    assert contract.validate(doc) == []
    assert alerts and 55 <= alerts[0]["at"] - timeline[0]["start"] <= 75
    assert any("rate" in w for w in alerts[0]["why"]) and any("mix" in w for w in alerts[0]["why"])


# ------------------------------------------------------------------ planner / reconciler
def analysis_fixture(free_gib=20.0, storm=False):
    gib = 2**30
    return {
        "models": [{"facts": {"model_id": "Qwen/Qwen3-1.7B", "max_position_embeddings": 40960},
                    "derived_features": {"is_text_llm": True, "kv_bytes_per_token": 114688, "weight_gib": 3.8}}],
        "hardware": {"facts": {"gpus": [{"memory_total_bytes": 32 * gib}]}, "derived_features": {"schedulable_gpu_slots": 4},
                     "observations": {"gpu": {"u": {"memory_used_bytes": (32 - free_gib) * gib}}}},
        "runtime": {"derived_features": {"kv_tokens_per_worker": {"interactive/stable": 23360}},
                    "observations": {"anomalies": [{"kind": "preemption_storm"}] if storm else []}},
        "traffic": {"facts": {"tasks": {"chat": {"share": 0.5, "isl_p50": 256}, "code": {"share": 0.5, "isl_p50": 400}}}},
    }


def seed_state():
    d = yaml.safe_load(open(os.path.join(ROOT, "deploy", "desired_state", "desired.yaml")))
    d["revision"] = planner.revision(d)
    return d


BUDGETS = yaml.safe_load(open(os.path.join(ROOT, "deploy", "desired_state", "safety-budgets.yaml")))


def test_planner_idempotent_and_explained():
    arts = {"osl_table": {"chat": {"p50": 120, "p90": 260}, "code": {"p50": 450, "p90": 900}}, "osl_version": "o0001"}
    a = planner.plan(seed_state(), analysis_fixture(), arts, BUDGETS)
    b = planner.plan(seed_state(), analysis_fixture(), arts, BUDGETS)
    assert a["revision"] == b["revision"]
    assert a["routing"]["reservation"]["capacity_tokens"]["interactive"] == 23360
    assert any(e.startswith("R1") for e in a["explain"]) and any(e.startswith("R2") for e in a["explain"])
    assert planner.validate(a, analysis_fixture(), BUDGETS)["ok"]
    again = planner.plan(a, analysis_fixture(), arts, BUDGETS)
    assert again["revision"] == a["revision"] and not again["explain"]


def test_planner_r3_grows_kv_with_headroom_or_caps_seqs_without():
    arts = {"osl_table": {"chat": {"p90": 260}, "code": {"p90": 900}}}
    grow = planner.plan(seed_state(), analysis_fixture(free_gib=20, storm=True), arts, BUDGETS)
    assert grow["worker_pools"]["interactive"]["engine"]["kv-cache-memory-bytes"] == "3584M"
    cap = planner.plan(seed_state(), analysis_fixture(free_gib=1, storm=True), arts, BUDGETS)
    seqs = int(cap["worker_pools"]["interactive"]["engine"]["max-num-seqs"])
    assert cap["worker_pools"]["interactive"]["engine"]["kv-cache-memory-bytes"] == "2560M"
    assert seqs == int(23360 / (0.5 * (256 + 260) + 0.5 * (400 + 900)))


def test_validator_rejects_over_budget_plans():
    d = seed_state()
    d["worker_pools"]["interactive"]["replicas"] = 4
    v = planner.validate(d, analysis_fixture(), BUDGETS)
    assert not v["ok"] and any("GPU slots" in e for e in v["errors"])
    d = seed_state()
    d["worker_pools"]["interactive"]["engine"]["kv-cache-memory-bytes"] = "512M"
    v = planner.validate(d, analysis_fixture(), BUDGETS)
    assert any("max-model-len" in e for e in v["errors"])


def test_diff_and_canary_render():
    d = seed_state()
    obs = copy.deepcopy(d)
    obs["routing"]["reservation"] = {"mode": "off", "quantile": "p90", "table": {}, "capacity_tokens": {}}
    assert planner.diff(d, obs) == []
    d["worker_pools"]["interactive"]["engine"]["max-num-seqs"] = "24"
    d["routing"]["profile"] = "KV_LOCALITY"
    acts = planner.diff(d, obs)
    assert {a["kind"] for a in acts} == {"worker_canary", "router_patch"}
    assert [a for a in acts if a["kind"] == "worker_canary"][0]["engine_changes"] == {"max-num-seqs": "24"}
    args = ["Qwen/Qwen3-1.7B", "--port=8000", "--max-num-seqs=64", "--enable-prefix-caching"]
    assert reconcile.render_args(args, {"max-num-seqs": "24", "new-flag": "1"}) == \
        ["Qwen/Qwen3-1.7B", "--port=8000", "--max-num-seqs=24", "--enable-prefix-caching", "--new-flag=1"]
    stable = {"apiVersion": "apps/v1", "kind": "Deployment",
              "metadata": {"name": "vllm-interactive", "namespace": "lic", "resourceVersion": "9", "labels": {"app": "vllm"}},
              "spec": {"replicas": 2, "selector": {"matchLabels": {"app": "vllm", "pool": "interactive", "track": "stable"}},
                       "template": {"metadata": {"labels": {"app": "vllm", "pool": "interactive", "track": "stable"}},
                                    "spec": {"containers": [{"name": "vllm", "args": args}]}}}, "status": {"x": 1}}
    can = reconcile.canary_manifest(stable, {"max-num-seqs": "24"})
    assert can["metadata"]["name"] == "vllm-interactive-canary" and "resourceVersion" not in can["metadata"]
    assert can["spec"]["selector"]["matchLabels"]["track"] == "canary" and can["spec"]["replicas"] == 1
    assert "--max-num-seqs=24" in can["spec"]["template"]["spec"]["containers"][0]["args"]
    assert stable["spec"]["selector"]["matchLabels"]["track"] == "stable"  # original untouched
    # booleans: vLLM rejects "--enforce-eager=True" (found by E9: the canary crash-looped)
    assert reconcile.render_args(args, {"enforce-eager": True}) == args + ["--enforce-eager"]
    assert reconcile.render_args(args, {"enable-prefix-caching": False})[-1] == "--no-enable-prefix-caching"


def test_release_gate():
    s = {"errors": 0, "tpot_p50": 0.010, "ttft_p95": 0.20}
    assert reconcile.gate({"errors": 0, "tpot_p50": 0.0105, "ttft_p95": 0.24}, s, BUDGETS)["pass"]
    g = reconcile.gate({"errors": 0, "tpot_p50": 0.0226, "ttft_p95": 0.2}, s, BUDGETS)
    assert not g["pass"] and "TPOT" in g["reasons"][0]
    assert not reconcile.gate({"errors": 2, "tpot_p50": 0.01, "ttft_p95": 0.2}, s, BUDGETS)["pass"]


def test_service_fit_is_monotone_and_uses_chosen_state():
    rng = random.Random(0)
    rows = []
    for _ in range(600):
        n = rng.randint(0, 60)
        tpot = (3 + 0.4 * n + rng.gauss(0, 0.5)) / 1000
        rows.append({"tpot": tpot, "status": "200", "osl": 100, "chosen_state": {"inflight": n, "running": n - 1},
                     "ttft": 0.15, "prompt_tokens": 6000})
    fit = calibrate.service_fit(rows)
    ks = sorted(fit["tpot_ms"])
    assert fit["ok"] and len(ks) >= 4
    assert all(fit["tpot_ms"][a] <= fit["tpot_ms"][b] for a, b in zip(ks, ks[1:]))
    assert 18 < fit["tpot_ms"][ks[-1]] < 30 and fit["prefill_ms_per_token"] == 0.025


def test_pipeline_plan_offline(tmp_path, monkeypatch):
    """cmd_plan end to end on a state dir: discovery docs + a validated OSL artifact -> a
    registered, validated plan with an explanation; a second run is a no-op."""
    from evolve import pipeline
    monkeypatch.setattr(pipeline, "STATE", str(tmp_path))
    an = analysis_fixture()
    an["models"][0]["facts"]["model_id"] = "Qwen/Qwen3-1.7B"
    pipeline.dump({"models": an["models"], "hardware": an["hardware"], "runtime": an["runtime"]}, "discovery", "latest-docs.json")
    pipeline.dump({"run": "r1", "revisions": {}}, "discovery", "latest.json")
    pipeline.dump(an["traffic"], "analysis", "traffic.json")
    reg = Registry(str(tmp_path))
    reg.put("osl", "o0001", {"table": {"chat": {"p50": 100, "p90": 200}, "code": {"p50": 400, "p90": 800}}}, "PLAN_GENERATED", "t")
    reg.transition("osl", "o0001", "VALIDATED", "t")

    class A:
        override = None
    v = pipeline.cmd_plan(A())
    assert v and reg.status("plan", v)["state"] == "VALIDATED"
    assert reg.history("plan")[0]["inputs"]["osl"] == "o0001"
    A.override = '{"engine": {"enforce-eager": true}}'
    v2 = pipeline.cmd_plan(A())
    assert v2 != v and "OVERRIDE" in reg.artifact("plan", v2)["explain"][-1]


def test_bench_counts_tokens_from_usage_and_aa_gate_passes():
    from evolve import bench
    recs = [{"status": 200, "ttft": 0.1, "tpot": 0.01, "tokens": 40, "osl": 40},
            {"status": 200, "ttft": 0.1, "tpot": 0.01, "tokens": 39, "osl": 40},   # truncated: an error
            {"status": 503, "osl": 10, "tokens": 0}]
    s = bench.summarize(recs)
    assert s["ok"] == 1 and s["errors"] == 2
    same = {"errors": 0, "tpot_p50": 0.0093, "ttft_p95": 0.42}
    assert reconcile.gate(same, same, BUDGETS)["pass"]  # A/A: a gate must pass identical arms


def test_rollout_done_waits_for_observed_generation():
    stale = {"metadata": {"generation": 5}, "status": {"observedGeneration": 4, "replicas": 2, "updatedReplicas": 2,
                                                        "readyReplicas": 2, "availableReplicas": 2}}
    assert not reconcile.rollout_done(stale, 2)
    mid = {"metadata": {"generation": 5}, "status": {"observedGeneration": 5, "replicas": 3, "updatedReplicas": 1,
                                                      "readyReplicas": 2, "availableReplicas": 2}}
    assert not reconcile.rollout_done(mid, 2)
    done = {"metadata": {"generation": 5}, "status": {"observedGeneration": 5, "replicas": 2, "updatedReplicas": 2,
                                                       "readyReplicas": 2, "availableReplicas": 2}}
    assert reconcile.rollout_done(done, 2)
