"""lic-evolve CLI: one entry point for every slow loop.

    python -m evolve.pipeline discover            model / hardware / runtime discovery -> change events
    python -m evolve.pipeline analyze  --tags T   traffic profile, regimes, drift alerts
    python -m evolve.pipeline dataset  --tags T   experience -> transitions -> dataset gate -> split
    python -m evolve.pipeline train    --dataset D   OSL predictor + profile bandit + ISL calibration, with OPE
    python -m evolve.pipeline shadow   --version B   candidate bandit decides on paper; agreement report
    python -m evolve.pipeline canary   --version B --fraction F --tags T   evaluate canary draws vs prod draws
    python -m evolve.pipeline promote  --version B   router policy learned, production = B
    python -m evolve.pipeline rollback --version B
    python -m evolve.pipeline plan                desired state from discovery + promoted artifacts, validated
    python -m evolve.pipeline reconcile --version DS   apply a validated plan (router patch / worker canary)
    python -m evolve.pipeline evolve              discover -> plan -> validate -> reconcile, one iteration
    python -m evolve.pipeline ledger [--kind K]

State lives under LIC_STATE_DIR (the /data PVC in the cluster, ./state on a laptop).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

import evolve  # noqa: F401  (puts router/ on sys.path)
from evolve import contract, planner, reconcile
from evolve.analyzers import hardware, model, runtime, traffic
from evolve.data import episodes, store, validate
from evolve.learn import bandit, calibrate, ope, predictor
from evolve.registry import IllegalTransition, Registry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLUSTER = os.path.exists("/var/run/secrets/kubernetes.io/serviceaccount/token")
STATE = os.environ.get("LIC_STATE_DIR") or ("/data" if os.path.isdir("/data") else os.path.join(ROOT, "state"))
ROUTER = os.environ.get("LIC_ROUTER_URL") or ("http://lic-router.lic" if INCLUSTER else "http://127.0.0.1:8080")
HUB = os.environ.get("LIC_HF_HUB") or ("/models/hf/hub" if os.path.isdir("/models/hf/hub") else os.path.expanduser("~/.cache/huggingface/hub"))


def p(*parts):
    path = os.path.join(STATE, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def dump(obj, *parts):
    with open(p(*parts), "w") as f:
        json.dump(obj, f, indent=1, default=str)
    return p(*parts)


def load(*parts, default=None):
    path = os.path.join(STATE, *parts)
    return json.load(open(path)) if os.path.exists(path) else default


def say(msg):
    print(f"[evolve {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kube():
    from evolve.k8s import Kube
    return Kube()


def prom():
    from evolve.prom import Prom
    return Prom()


def router_state() -> dict:
    import httpx
    return httpx.get(ROUTER + "/admin/state", timeout=10).json()


def router_set(change: dict, actor: str):
    import httpx
    r = httpx.post(ROUTER + "/admin/config", json=change, headers={"x-lic-actor": actor}, timeout=10)
    r.raise_for_status()
    return r.json()


# ------------------------------------------------------------------ discovery
def cmd_discover(a):
    pr, ku = prom(), kube()
    models = model.discover(HUB, only=a.models.split(",") if a.models else None)
    hw = hardware.discover(pr, ku)[0]
    rt = runtime.discover(pr, ku, router_state=router_state(), model_docs=models)
    for d in models + [hw, rt]:
        errs = contract.validate(d)
        if errs:
            raise SystemExit(f"contract violation in {d['source']} {d['entity_id']}: {errs}")
    run = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    prev = load("discovery", "latest.json", default={})
    cur = {"run": run, "revisions": {d["entity_id"]: d["revision"] for d in models + [hw, rt]}}
    events = []
    for k, rev in cur["revisions"].items():
        old = prev.get("revisions", {}).get(k)
        if old != rev:
            events.append({"entity": k, "kind": "new" if old is None else "changed", "from": old, "to": rev})
    for k in set(prev.get("revisions", {})) - set(cur["revisions"]):
        events.append({"entity": k, "kind": "gone"})
    dump(models, "discovery", run, "models.json")
    dump(hw, "discovery", run, "hardware.json")
    dump(rt, "discovery", run, "runtime.json")
    dump(events, "discovery", run, "events.json")
    dump(cur, "discovery", "latest.json")
    dump({"models": models, "hardware": hw, "runtime": rt}, "discovery", "latest-docs.json")
    llms = [m for m in models if m["derived_features"].get("is_text_llm")]
    say(f"discovery {run}: {len(models)} model snapshots ({len(llms)} text LLMs), "
        f"{hw['derived_features']['physical_gpus']} GPU / {hw['derived_features']['schedulable_gpu_slots']} slots, "
        f"runtime anomalies {rt['derived_features']['anomalies']}, change events {len(events)}")
    for e in events[:20]:
        say(f"  change: {e['kind']:7s} {e['entity']}")
    chk = rt["derived_features"].get("kv_prediction_check")
    if chk:
        say(f"  KV prediction check: {chk}")
    return {"run": run, "events": events}


def cmd_analyze(a):
    exp = store.load(STATE, tags=a.tags.split(",") if a.tags else None,
                     since=time.time() - a.since_min * 60 if a.since_min else None)
    doc, timeline, alerts = traffic.analyze(exp, width_s=a.window, capacity_rps=a.capacity_rps)
    assert not contract.validate(doc), contract.validate(doc)
    dump(doc, "analysis", "traffic.json")
    dump(timeline, "analysis", "regime_timeline.json")
    dump(alerts, "analysis", "drift_alerts.json")
    say(f"traffic: {doc['facts']['requests']} requests, rate mean {doc['derived_features']['rate_mean']}/s, "
        f"burstiness CV {doc['derived_features']['burstiness_cv']}, reuse {doc['derived_features']['prefix_reuse_mean']}, "
        f"{len(alerts)} change points, regimes {doc['derived_features']['regimes']}")
    for al in alerts:
        say(f"  drift at +{al['at'] - timeline[0]['start']:.0f}s: {', '.join(al['why'])}")
    return doc


# ------------------------------------------------------------------ data + learning
def cmd_dataset(a):
    exp = store.load(STATE, tags=a.tags.split(",") if a.tags else None,
                     since=time.time() - a.since_min * 60 if a.since_min else None)
    ds = episodes.build(exp, slo_ttft=a.slo_ttft, slo_tpot=a.slo_tpot)
    rep = validate.validate(ds, min_cell=a.min_cell)
    split = episodes.split_chronological(ds["rows"])
    did = a.id or time.strftime("ds%Y%m%dT%H%M%S", time.gmtime())
    dump({"rows": ds["rows"], "safety": ds["safety"], "split": {k: [r["request_id"] + f"#{r['attempt']}" for r in v] for k, v in split.items()},
          "tags": a.tags, "slo": ds["slo"]}, "datasets", did, "dataset.json")
    dump(rep, "datasets", did, "gate.json")
    say(f"dataset {did}: {rep['rows']} transitions, {rep['safety_rows']} rejected rows; split "
        f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])}; hard gates {'PASS' if rep['ok'] else 'FAIL'}")
    for k, g in rep["gates"].items():
        flag = "ok " if g["ok"] else ("FAIL" if g.get("hard") else "warn")
        detail = {kk: vv for kk, vv in g.items() if kk not in ("ok", "hard", "cells", "examples", "note")}
        say(f"  [{flag}] {k}: {json.dumps(detail)[:150]}")
    if not rep["ok"]:
        raise SystemExit(2)
    return did


def _split_rows(did):
    d = load("datasets", did, "dataset.json")
    key = {r["request_id"] + f"#{r['attempt']}": r for r in d["rows"]}
    return {k: [key[i] for i in v] for k, v in d["split"].items()}, d


def ope_compare(rows, art, prod_arm: str | None):
    """OPE of the candidate bandit (greedy) and of a fixed production profile on the same rows."""
    arms = art["arms"]
    q = lambda r, arm: bandit.predict(art, r["x"])[arm] if arm in art["arms"] else 0.0  # noqa: E731
    out = {}
    tp, attach = ope.deterministic_target(lambda r: bandit.greedy(art, r["x"]))
    attach(rows, arms)
    out["candidate"] = ope.estimate(rows, tp, q=q)
    if prod_arm:
        tp2, attach2 = ope.deterministic_target(lambda r: prod_arm)
        attach2(rows, arms)
        out["production"] = ope.estimate(rows, tp2, q=q)
    return out


def cmd_train(a):
    reg = Registry(STATE)
    split, d = _split_rows(a.dataset)
    gate = load("datasets", a.dataset, "gate.json")
    inputs = {"dataset": a.dataset, "dataset_gate": gate["ok"]}
    # 1) OSL predictor
    table = predictor.fit(split["train"] + split["val"])
    ev = predictor.evaluate(table, split["test"])
    cov = ev.get("*", {}).get("p90", {}).get("coverage")
    ov = reg.next_version("osl", "o")
    reg.put("osl", ov, {"table": table, "version": ov}, "PLAN_GENERATED", "learning-controller", {"test": ev}, inputs)
    # under-coverage is the dangerous side (reservations too small -> preemptions); over-coverage
    # only wastes KV, and is unavoidable when a task's output length is (nearly) constant
    # per task, fail only on *significant* under-coverage: a task with n=19 test rows has a
    # standard error of ~0.07 on its coverage, so 0.79 is not evidence of a bad quantile
    def upper(v):
        return v["p90"]["coverage"] + 1.645 * (0.09 / v["n"]) ** 0.5
    worst = min((v["p90"]["coverage"] for t, v in ev.items() if t != "*"), default=None)
    ok = cov is not None and cov >= 0.90 - a.cov_tol and all(upper(v) >= 0.90 - a.cov_tol for t, v in ev.items() if t != "*")
    note = "conservative" if ok and cov > 0.90 + a.cov_tol else ""
    reg.transition("osl", ov, "VALIDATED" if ok else "REJECTED", "learning-controller",
                   {"p90_coverage_test": cov, "worst_task_p90_coverage": worst, "tolerance": a.cov_tol, "note": note})
    say(f"OSL predictor {ov}: p90 coverage on held-out test {cov} (worst task {worst}) -> {'VALIDATED' if ok else 'REJECTED'} {note}")
    for t, v in ev.items():
        if t != "*":
            say(f"  {t:10s} n={v['n']:4d}  p50 cov {v['p50']['coverage']:.2f}  p90 cov {v['p90']['coverage']:.2f}  "
                f"p95 cov {v['p95']['coverage']:.2f}  q90={table.get(t, {}).get('p90')}")
    # 2) ISL calibration
    st = router_state() if not a.offline else {"isl_chars_per_token": 4.0}
    cal = calibrate.isl_ratio(split["train"], st.get("isl_chars_per_token", 4.0))
    if cal.get("ok"):
        cv = reg.next_version("isl", "i")
        reg.put("isl", cv, cal, "PLAN_GENERATED", "learning-controller", cal, inputs)
        reg.transition("isl", cv, "VALIDATED" if cal["mape_after"] < cal["mape_before"] else "REJECTED", "learning-controller", cal)
        say(f"ISL calibration {cv}: chars/token {cal['previous']} -> {cal['chars_per_token']}, "
            f"MAPE {cal['mape_before']:.1%} -> {cal['mape_after']:.1%}")
    # 2b) service model (the cost model's milliseconds)
    sf = calibrate.service_fit(split["train"] + split["val"])
    if sf["ok"]:
        sv = reg.next_version("service", "s")
        art = {"tpot_ms": sf["tpot_ms"], **({"prefill_ms_per_token": sf["prefill_ms_per_token"]} if "prefill_ms_per_token" in sf else {})}
        reg.put("service", sv, art, "PLAN_GENERATED", "learning-controller", sf, inputs)
        reg.transition("service", sv, "VALIDATED", "learning-controller", sf)
        say(f"service model {sv}: TPOT ms by batch {sf['tpot_ms']} (n per bin {sf['bins']}), "
            f"prefill ms/token {sf.get('prefill_ms_per_token')}")
    # 3) bandit
    if gate["ope_allowed"]:
        bv = reg.next_version("bandit", "b")
        art = bandit.fit(split["train"] + split["val"], version=bv, epsilon=a.epsilon)
        res = ope_compare(split["test"], art, a.prod_arm)
        reg.put("bandit", bv, art, "PLAN_GENERATED", "learning-controller", {"ope": res}, inputs)
        c, pr_ = res["candidate"], res.get("production", {})
        better = c.get("verdict") == "ok" and pr_.get("verdict") == "ok" and c["dr"] > pr_["dr"] + a.min_gain
        reg.transition("bandit", bv, "VALIDATED" if better else "REJECTED", "learning-controller",
                       {"candidate_dr": c.get("dr"), "production_dr": pr_.get("dr"), "min_gain": a.min_gain,
                        "ess": c.get("ess"), "verdict": c.get("verdict")})
        say(f"bandit {bv}: trained on {art['trained_on']}")
        say(f"  OPE on held-out test (n={c.get('n')}, ESS {c.get('ess')}): candidate DR {c.get('dr')} {c.get('dr_ci90')}, "
            f"SNIPS {c.get('snips')}; production '{a.prod_arm}' DR {pr_.get('dr')} {pr_.get('dr_ci90')}; logged {c.get('logged_value')}")
        say(f"  -> {'VALIDATED' if better else 'REJECTED'}")
    else:
        say("bandit: skipped, logs are deterministic (no propensity overlap); collect with policy=learned or a canary first")


def _bandit(version):
    return Registry(STATE).artifact("bandit", version)


def cmd_shadow(a):
    reg = Registry(STATE)
    art = _bandit(a.version)
    router_set({"learned": {"mode": "shadow", "candidate": art}}, "learning-controller")
    reg.transition("bandit", a.version, "SHADOW", "learning-controller", {"router": ROUTER})
    say(f"{a.version} in SHADOW: the router logs its greedy arm next to every real decision")


def cmd_shadow_report(a):
    exp = store.load(STATE, tags=a.tags.split(",") if a.tags else None)
    rows = [d for d in exp["decision"] if d.get("shadow") and d["shadow"].get("version") == a.version and d.get("action")]
    agree = sum(1 for d in rows if d["shadow"]["arm"] == d["action"]["arm"])
    by: dict[str, int] = {}
    for d in rows:
        by[d["shadow"]["arm"]] = by.get(d["shadow"]["arm"], 0) + 1
    rep = {"rows": len(rows), "agreement": round(agree / len(rows), 3) if rows else None, "shadow_arm_mix": by}
    say(f"shadow {a.version}: {rep}")
    return rep


def cmd_canary(a):
    reg = Registry(STATE)
    art = _bandit(a.version)
    router_set({"learned": {"mode": "canary", "candidate": art, "canary_fraction": a.fraction}}, "learning-controller")
    reg.transition("bandit", a.version, "CANARY", "learning-controller", {"fraction": a.fraction})
    say(f"{a.version} in CANARY at {a.fraction:.0%} of requests")


def cmd_canary_report(a):
    """Compare canary draws with production draws on the same traffic (randomised by the router)."""
    exp = store.load(STATE, tags=a.tags.split(",") if a.tags else None)
    exp["decision"] = [d for d in exp["decision"] if (d.get("shadow") or {}).get("version") == a.version or not d.get("action")]
    ds = episodes.build(exp, slo_ttft=a.slo_ttft, slo_tpot=a.slo_tpot)
    groups = {"canary": [r for r in ds["rows"] if r["draw"] == "canary"], "prod": [r for r in ds["rows"] if r["draw"] == "prod"]}
    rep = {}
    for k, rs in groups.items():
        rs = [r for r in rs if r["reward"] is not None]
        if rs:
            ttfts = sorted(r["ttft"] for r in rs if r["ttft"] is not None)
            rep[k] = {"n": len(rs), "reward": round(sum(r["reward"] for r in rs) / len(rs), 4),
                      "slo": round(sum(r["slo_met"] for r in rs) / len(rs), 4), "failed": sum(r["failed"] for r in rs),
                      "ttft_p95": round(ttfts[int(0.95 * (len(ttfts) - 1))], 3) if ttfts else None}
    import random as _r
    if "canary" in rep and "prod" in rep:
        rng = _r.Random(0)
        c = [r["reward"] for r in groups["canary"] if r["reward"] is not None]
        p_ = [r["reward"] for r in groups["prod"] if r["reward"] is not None]
        diffs = sorted(sum(rng.choice(c) for _ in c) / len(c) - sum(rng.choice(p_) for _ in p_) / len(p_) for _ in range(400))
        rep["diff_ci90"] = [round(diffs[20], 4), round(diffs[379], 4)]
    say(f"canary report {a.version}: {json.dumps(rep)}")
    dump(rep, "reports", f"canary-{a.version}.json")
    return rep


def cmd_promote(a):
    reg = Registry(STATE)
    art = _bandit(a.version)
    router_set({"policy": "learned", "learned": {"mode": "off", "production": art, "candidate": None}}, "learning-controller")
    reg.transition("bandit", a.version, "PROMOTED", "learning-controller", {"evidence": load("reports", f"canary-{a.version}.json")})
    say(f"{a.version} PROMOTED: router policy=learned, production bandit {a.version}")


def cmd_rollback(a):
    reg = Registry(STATE)
    router_set({"learned": {"mode": "off", "candidate": None}}, "learning-controller")
    st = reg.status("bandit", a.version)["state"]
    if st == "PROMOTED":
        router_set({"policy": "cost"}, "learning-controller")
    reg.transition("bandit", a.version, "ROLLED_BACK", "learning-controller", {"evidence": load("reports", f"canary-{a.version}.json")})
    say(f"{a.version} ROLLED_BACK")


# ------------------------------------------------------------------ plan + reconcile
def _desired_current():
    cur = load("desired_state", "current.json")
    if cur is None:
        cur = yaml.safe_load(open(os.path.join(ROOT, "deploy", "desired_state", "desired.yaml")))
        cur["revision"] = planner.revision(cur)
    return cur


def _budgets():
    return yaml.safe_load(open(os.path.join(ROOT, "deploy", "desired_state", "safety-budgets.yaml")))


def cmd_plan(a):
    reg = Registry(STATE)
    docs = load("discovery", "latest-docs.json")
    if not docs:
        raise SystemExit("run discover first")
    analysis = {"models": docs["models"], "hardware": docs["hardware"], "runtime": docs["runtime"], "traffic": load("analysis", "traffic.json")}
    arts = {}
    ov = reg.current("osl", "VALIDATED") or reg.current("osl", "PROMOTED")
    if ov:
        arts["osl_table"] = reg.artifact("osl", ov)["table"]
        arts["osl_version"] = ov
    sv = reg.current("service", "VALIDATED") or reg.current("service", "PROMOTED")
    if sv:
        arts["service_model"] = reg.artifact("service", sv)
        arts["service_version"] = sv
    iv = reg.current("isl", "VALIDATED") or reg.current("isl", "PROMOTED")
    if iv:
        arts["isl_chars_per_token"] = reg.artifact("isl", iv)["chars_per_token"]
    budgets = _budgets()
    cur = _desired_current()
    new = planner.plan(cur, analysis, arts, budgets)
    if a.override:  # an operator change request goes through the same validator and gates
        ov_ = json.loads(a.override)
        new["worker_pools"]["interactive"]["engine"].update(ov_.get("engine", {}))
        new["routing"].update(ov_.get("routing", {}))
        new["explain"].append(f"OVERRIDE by operator: {a.override}")
        new["revision"] = planner.revision(new)
    if getattr(a, "retry", None):  # same content as a plan that was rolled back: retrying must be explicit
        new["retry"] = a.retry
        new["explain"].append(f"RETRY #{a.retry} requested by operator")
        new["revision"] = planner.revision(new)
    if new["revision"] == cur.get("revision") or not new["explain"]:
        say(f"plan: no change (desired state {cur.get('revision')} still holds)")
        return None
    v = new["revision"]
    try:
        reg.put("plan", v, new, "PLAN_GENERATED", "planner", {"explain": new["explain"]},
                {"discovery": load("discovery", "latest.json", default={}).get("run"), "osl": ov, "isl": iv, "service": sv,
                 "from": cur.get("revision")})
    except IllegalTransition:
        say(f"plan {v} already registered ({reg.status('plan', v)['state']})")
        return v
    val = planner.validate(new, analysis, budgets)
    reg.transition("plan", v, "VALIDATED" if val["ok"] else "REJECTED", "validator", val)
    say(f"plan {v} from {cur.get('revision')}:")
    for e in new["explain"]:
        say(f"  {e}")
    say(f"  validator: {'OK' if val['ok'] else 'REJECTED'} {val['errors']} checks={json.dumps(val['checks'])}")
    with open(p("desired_state", v, "desired.yaml"), "w") as f:
        yaml.safe_dump({k: v_ for k, v_ in new.items()}, f, sort_keys=False)
    return v if val["ok"] else None


def cmd_reconcile(a):
    reg = Registry(STATE)
    v = a.version
    desired = reg.artifact("plan", v)
    if reg.status("plan", v)["state"] != "VALIDATED":
        raise SystemExit(f"plan {v} is {reg.status('plan', v)['state']}, not VALIDATED")
    ku = kube()
    obs = reconcile.observed(ku, ROUTER)
    acts = planner.diff(desired, obs)
    say(f"reconcile {v}: {len(acts)} actions {[x['kind'] for x in acts]}")
    if not acts:
        reg.transition("plan", v, "PROMOTED", "reconciler", {"actions": []})
        dump(desired, "desired_state", "current.json")
        return
    budgets = _budgets()
    results = []
    reg.transition("plan", v, "CANARY", "reconciler", {"actions": acts})
    for act in acts:
        if act["kind"] == "router_patch":
            res = reconcile.router_patch(ROUTER, act["change"], watch_s=a.watch_s, prom=prom(), log=say)
        elif act["kind"] == "worker_canary":
            res = reconcile.worker_canary(ku, ROUTER, act["engine_changes"], budgets, log=say, bench_n=a.bench_n)
        else:
            res = {"result": "ROLLED_BACK", "evidence": {"why": f"unsupported action {act['kind']}"}}
        results.append({"action": act, **res})
        say(f"  {act['kind']}: {res['result']}")
        if res["result"] != "PROMOTED":
            break
    final = "PROMOTED" if all(r["result"] == "PROMOTED" for r in results) and len(results) == len(acts) else "ROLLED_BACK"
    reg.transition("plan", v, final, "reconciler", {"results": results})
    if final == "PROMOTED":
        dump(desired, "desired_state", "current.json")
    say(f"plan {v}: {final}")


def cmd_evolve(a):
    cmd_discover(a)
    v = cmd_plan(a)
    if v and a.apply:
        a.version = v
        cmd_reconcile(a)


def cmd_ledger(a):
    for e in Registry(STATE).history(a.kind):
        print(f"{time.strftime('%m-%d %H:%M:%S', time.localtime(e['ts']))}  {e['kind']:7s} {e['version']:16s} "
              f"{str(e['from']):15s} -> {e['to']:12s} by {e['actor']:20s} {json.dumps(e['evidence'], default=str)[:160]}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lic-evolve")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("discover")
    s.add_argument("--models", help="comma-separated model ids (default: every snapshot in the HF cache)")
    s = sub.add_parser("analyze")
    s.add_argument("--tags")
    s.add_argument("--since-min", type=float)
    s.add_argument("--window", type=float, default=10.0)
    s.add_argument("--capacity-rps", type=float, default=50.0)
    s = sub.add_parser("dataset")
    s.add_argument("--tags")
    s.add_argument("--since-min", type=float)
    s.add_argument("--id")
    s.add_argument("--slo-ttft", type=float, default=1.0)
    s.add_argument("--slo-tpot", type=float, default=0.05)
    s.add_argument("--min-cell", type=int, default=20)
    s = sub.add_parser("train")
    s.add_argument("--dataset", required=True)
    s.add_argument("--epsilon", type=float, default=0.1)
    s.add_argument("--prod-arm", default="LOAD_BALANCED")
    s.add_argument("--min-gain", type=float, default=0.01)
    s.add_argument("--cov-tol", type=float, default=0.05)
    s.add_argument("--offline", action="store_true")
    for name in ("shadow", "promote", "rollback"):
        s = sub.add_parser(name)
        s.add_argument("--version", required=True)
    s = sub.add_parser("shadow-report")
    s.add_argument("--version", required=True)
    s.add_argument("--tags")
    s = sub.add_parser("canary")
    s.add_argument("--version", required=True)
    s.add_argument("--fraction", type=float, default=0.2)
    s = sub.add_parser("canary-report")
    s.add_argument("--version", required=True)
    s.add_argument("--tags")
    s.add_argument("--slo-ttft", type=float, default=1.0)
    s.add_argument("--slo-tpot", type=float, default=0.05)
    s = sub.add_parser("plan")
    s.add_argument("--override", help='operator change request, e.g. {"engine":{"enforce-eager":true}}')
    s.add_argument("--retry", type=int, help="re-propose a plan whose identical revision was already rolled back")
    s = sub.add_parser("reconcile")
    s.add_argument("--version", required=True)
    s.add_argument("--watch-s", type=float, default=30)
    s.add_argument("--bench-n", type=int, default=120)
    s = sub.add_parser("evolve")
    s.add_argument("--models")
    s.add_argument("--override")
    s.add_argument("--apply", action="store_true")
    s.add_argument("--watch-s", type=float, default=30)
    s.add_argument("--bench-n", type=int, default=120)
    s = sub.add_parser("ledger")
    s.add_argument("--kind")
    a = ap.parse_args(argv)
    say(f"state={STATE} router={ROUTER}")
    globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    sys.exit(main())
