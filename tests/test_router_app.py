"""End-to-end router tests against a fake vLLM (no GPU, no cluster)."""
import json
import os
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import fake_vllm


@pytest.fixture
def rt(tmp_path, monkeypatch):
    monkeypatch.setenv("LIC_STATIC_WORKERS", "interactive=http://w0,interactive=http://w1")
    monkeypatch.setenv("LIC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LIC_ROUTER_CONFIG", str(tmp_path / "none.yaml"))
    fake_vllm.STATE.clear()
    import app as app_mod
    monkeypatch.setattr(app_mod, "CONFIG_PATH", str(tmp_path / "none.yaml"))
    with TestClient(app_mod.app) as c:
        app_mod.router.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_vllm.app))
        for _ in range(100):
            if len(app_mod.router.workers) == 2:
                break
            time.sleep(0.02)
        yield c, app_mod, tmp_path


def chat(c, n=8, headers=None, text="hello world " * 40):
    body = {"model": "qwen3", "messages": [{"role": "user", "content": text}], "max_tokens": n, "stream": True}
    r = c.post("/v1/chat/completions", json=body, headers=headers or {})
    return r


def rows(tmp_path, app_mod, kind=None):
    deadline = time.time() + 2
    while time.time() < deadline and app_mod.router.exp.q is not None and not app_mod.router.exp.q.empty():
        time.sleep(0.02)
    time.sleep(0.05)
    out = []
    d = tmp_path / "experience"
    for f in d.glob("*.jsonl"):
        out += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return [r for r in out if kind is None or r["type"] == kind]


def test_stream_proxied_and_logged(rt):
    c, m, tmp = rt
    r = chat(c, n=8, headers={"x-request-id": "req-1", "x-task-type": "code", "x-lic-tag": "t1"})
    assert r.status_code == 200
    assert r.text.count("data: ") >= 10 and "[DONE]" in r.text
    assert r.headers["x-request-id"] == "req-1"
    dec = [x for x in rows(tmp, m, "decision") if x["request_id"] == "req-1"]
    out = [x for x in rows(tmp, m, "outcome") if x["request_id"] == "req-1"]
    assert len(dec) == 1 and len(out) == 1
    d, o = dec[0], out[0]
    assert d["policy"] == "rr" and d["propensity"] == 1.0 and d["request"]["task"] == "code" and d["tag"] == "t1"
    assert d["action"]["worker"] in {c_["id"] for c_ in d["candidates"]}
    assert o["status"] == "200" and o["completion_tokens"] == 8 and o["ttft_s"] is not None
    assert d["feature_max_ts"] <= d["decision_ts"]


def test_cost_policy_logs_terms(rt):
    c, m, tmp = rt
    c.post("/admin/config", json={"policy": "cost", "profile": "KV_LOCALITY"})
    chat(c, headers={"x-request-id": "req-c"})
    d = [x for x in rows(tmp, m, "decision") if x["request_id"] == "req-c"][0]
    assert d["action"]["arm"] == "KV_LOCALITY" and d["propensity"] == 1.0
    assert set(d["cost"]["terms"]) == {"queue", "prefill", "decode", "interference", "risk", "reuse"}
    assert d["policy_version"].startswith("cost:KV_LOCALITY@r")


def test_learned_without_artifact_explores_uniformly(rt):
    c, m, tmp = rt
    c.post("/admin/config", json={"policy": "learned"})
    for i in range(60):
        chat(c, headers={"x-request-id": f"u{i}"})
    ds = [x for x in rows(tmp, m, "decision") if x["request_id"].startswith("u")]
    assert all(abs(d["propensity"] - 1 / 4) < 1e-3 for d in ds)
    assert len({d["action"]["arm"] for d in ds}) == 4


def test_canary_logs_mixture_propensity(rt):
    c, m, tmp = rt
    from learned import ARMS, FEATURES
    cand = {"version": "b-test", "arms": ARMS, "features": FEATURES, "epsilon": 0.0,
            "weights": {a: [1.0 if (a == "KV_LOCALITY" and i == 0) else 0.0 for i in range(len(FEATURES))] for a in ARMS}}
    c.post("/admin/config", json={"policy": "cost", "profile": "LOAD_BALANCED",
                                  "learned": {"mode": "canary", "canary_fraction": 0.25, "candidate": cand}})
    for i in range(40):
        chat(c, headers={"x-request-id": f"k{i}"})
    ds = [x for x in rows(tmp, m, "decision") if x["request_id"].startswith("k")]
    for d in ds:
        assert d["dist"] == {"LOAD_BALANCED": 0.75, "KV_LOCALITY": 0.25}
        assert d["propensity"] == d["dist"][d["action"]["arm"]]
        assert d["shadow"]["arm"] == "KV_LOCALITY" and d["shadow"]["version"] == "b-test"
    assert {d["draw"] for d in ds} == {"prod", "canary"}


def test_sim_osl_header_never_reaches_decision_features(rt):
    c, m, tmp = rt
    c.post("/admin/config", json={"policy": "learned"})
    chat(c, n=64, headers={"x-request-id": "a"})
    chat(c, n=64, headers={"x-request-id": "b", "x-lic-sim-output-tokens": "5"})
    ds = {x["request_id"]: x for x in rows(tmp, m, "decision")}
    assert ds["a"]["request"] == ds["b"]["request"]
    xa, xb = ds["a"]["x"], ds["b"]["x"]
    for k in ("isl_k", "ceiling_k", "task_chat"):
        assert xa[k] == xb[k]
    sent = [b for st in fake_vllm.STATE.values() for b in st["bodies"]]
    assert sorted(b["max_tokens"] for b in sent) == [5, 64]
    outs = {x["request_id"]: x for x in rows(tmp, m, "outcome")}
    assert outs["b"]["completion_tokens"] == 5 and outs["b"]["sim_osl"] == 5


def test_breaker_ejects_failing_worker(rt):
    c, m, tmp = rt
    fake_vllm.host_state("w1")["mode"] = "http500"
    codes = [chat(c, headers={"x-request-id": f"f{i}"}).status_code for i in range(6)]
    assert codes.count(500) == 1  # first hit on w1 fails, then w1 is ejected
    w1 = m.router.workers["interactive-1"]
    assert w1.fail_streak == 1 and w1.fail_until > time.monotonic()
    ctl = [x for x in rows(tmp, m, "control") if x["event"] == "eject"]
    assert ctl and ctl[0]["worker"] == "interactive-1"


def test_stream_cut_is_recorded_not_hidden(rt):
    c, m, tmp = rt
    fake_vllm.host_state("w0")["mode"] = "cut"
    fake_vllm.host_state("w1")["mode"] = "cut"
    try:
        chat(c, n=10, headers={"x-request-id": "cut1"})
    except Exception:
        pass
    o = [x for x in rows(tmp, m, "outcome") if x["request_id"] == "cut1"]
    # through the in-process ASGI transport the failure surfaces before headers (upstream_error);
    # against a real socket it surfaces mid-stream (upstream_cut). Both must be recorded and eject.
    assert o and {x["status"] for x in o} <= {"upstream_cut", "upstream_error", 502}
    assert any(x["event"] == "eject" for x in rows(tmp, m, "control"))


def test_rejection_keeps_a_row(rt):
    c, m, tmp = rt
    c.post("/admin/config", json={"admission": {"queue_timeout_s": 0.2}})
    r = chat(c, headers={"x-request-id": "rej", "x-lic-pin-worker": "nope"})
    assert r.status_code == 503
    d = [x for x in rows(tmp, m, "decision") if x["request_id"] == "rej"][0]
    o = [x for x in rows(tmp, m, "outcome") if x["request_id"] == "rej"][0]
    assert d["action"] is None and d["reject_reason"] == "queue_timeout" and o["status"] == 503


def test_config_validation_and_audit(rt):
    c, m, tmp = rt
    assert c.post("/admin/config", json={"profile": "NOPE"}).status_code == 400
    assert c.post("/admin/config", json={"reservation": {"mode": "x"}}).status_code == 400
    st = c.post("/admin/config", json={"profile": "SLO_PRIORITY"}, headers={"x-lic-actor": "adaptive-controller"}).json()
    assert st["profile"] == "SLO_PRIORITY"
    ev = [x for x in rows(tmp, m, "control") if x["event"] == "config_change"]
    assert ev[-1]["actor"] == "adaptive-controller"


def test_engine_scrape_populates_state(rt):
    c, m, tmp = rt
    fake_vllm.host_state("w0")["kv_usage"] = 0.77
    time.sleep(1.3)
    st = c.get("/admin/state").json()
    w0 = [w for w in st["workers"] if w["id"] == "interactive-0"][0]
    assert w0["engine"]["kv_usage"] == 0.77
