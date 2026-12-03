"""lic-router: an OpenAI-compatible router in front of vLLM pods.

Request path:  Traefik ingress -> this router -> vLLM pod (OpenAI server) -> streamed back.

Responsibilities (playbook 9.3, Phase 3, and the evolution lab):
  1. parse the OpenAI request; estimate prompt tokens; read session id, task type, priority
  2. pick a pool (interactive / long) by prompt length
  3. hard constraints first: health, circuit breaker, in-flight cap, KV quantile reservation;
     a bounded wait queue, 429 when full, 503 on queue timeout
  4. pick a worker with the active policy (policies.py, costmodel.py, learned.py); the action
     distribution and propensity of every decision are logged
  5. proxy the response, streaming SSE chunks unchanged; a client disconnect closes the
     upstream stream, so vLLM aborts the request and frees its KV blocks
  6. retry once on a connection error that happens before any byte was sent; eject failing
     workers with exponential backoff (reactive controller)
  7. export Prometheus metrics and write decision/outcome rows to the experience store

Workers are discovered from Kubernetes EndpointSlices (only ready pods are used), or from
LIC_STATIC_WORKERS="pool=http://host:port,..." when running outside a cluster.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import resource
import time
import uuid
from contextlib import asynccontextmanager

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from costmodel import PROFILES
from decide import Decider
from policies import RequestCtx, Worker, block_hashes
from telemetry import ExperienceWriter, now_ts

CONFIG_PATH = os.environ.get("LIC_ROUTER_CONFIG", "/etc/lic-router/router.yaml")
DEFAULT_CONFIG = {
    "policy": "rr",
    "profile": "LOAD_BALANCED",      # cost-model profile used by policy "cost"
    "pools": {"interactive": {"service": "vllm-interactive"}},
    "namespace": "lic",
    "long_pool": None,             # e.g. "long": prompts above long_prompt_tokens go there
    "long_prompt_tokens": 3000,
    "admission": {
        "max_inflight_per_worker": 0,  # 0 = unlimited (the engine queues instead)
        "max_queue": 0,                # 0 = unbounded router queue
        "queue_timeout_s": 30.0,
        "max_batch_inflight": 0,       # cap on x-priority: batch requests in flight (0 = no cap)
    },
    # Stage 7: reserve KV per request = prompt + a quantile of the predicted output length
    "reservation": {
        "mode": "off",                 # off | ceiling | quantile
        "quantile": "p90",
        "table": {},                   # task -> {p50, p90, p95, p99}, from the OSL predictor artifact
        "capacity_tokens": {},         # pool -> KV tokens per worker, from discovery
        "margin": 0.0,
    },
    # Stage 6: learned profile selection. mode is relative to the production policy:
    #   shadow = candidate decides on paper only; canary = candidate acts on canary_fraction
    "learned": {"mode": "off", "canary_fraction": 0.2, "production": None, "candidate": None},
    "service_model": {},             # overrides costmodel.DEFAULT_SERVICE (re-fitted offline)
    "isl_chars_per_token": 4.0,      # tokenizer-free prompt estimate, calibrated offline
    "breaker": {"base_s": 2.0, "max_s": 60.0, "scrape_fail_eject": 3},
    "scrape_interval_s": 1.0,
    "discovery_interval_s": 2.0,
    "fail_cooldown_s": 5.0,
}

# ---------------------------------------------------------------- metrics
REQS = Counter("lic_router_requests_total", "Requests by outcome", ["pool", "worker", "policy", "code"])
REJECT = Counter("lic_router_rejected_total", "Requests rejected by admission", ["pool", "reason"])
RETRY = Counter("lic_router_retries_total", "Retries after connect errors", ["pool"])
DECISION = Histogram("lic_router_decision_seconds", "Time to pick a worker",
                     buckets=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2))
QWAIT = Histogram("lic_router_queue_wait_seconds", "Time waiting for admission", ["pool"],
                  buckets=(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30))
TTFT = Histogram("lic_router_ttft_seconds", "First byte from worker, as seen by the router", ["pool"],
                 buckets=(0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 60))
QDEPTH = Gauge("lic_router_queue_depth", "Requests waiting for admission", ["pool"])
INFLIGHT = Gauge("lic_router_inflight", "In-flight requests per worker", ["pool", "worker"])
READY = Gauge("lic_router_worker_ready", "1 if the worker is routable", ["pool", "worker"])
OVERLAP = Histogram("lic_router_predicted_overlap_blocks", "Predicted prefix overlap of the chosen worker",
                    ["pool"], buckets=(0, 1, 2, 4, 8, 16, 32, 64, 128))
ARM = Counter("lic_router_arm_total", "Chosen cost-model profile", ["arm", "draw"])
EJECT = Counter("lic_router_ejections_total", "Circuit-breaker ejections", ["worker", "reason"])
RESERVED = Gauge("lic_router_reserved_kv_tokens", "KV tokens reserved by the reservation gate", ["pool", "worker"])
PROFILE = Gauge("lic_router_profile", "1 for the active cost profile", ["profile"])
EXP = Counter("lic_router_experience_rows_total", "Experience rows emitted", ["type"])

METRIC_RE = re.compile(r"^(vllm:num_requests_running|vllm:num_requests_waiting|vllm:kv_cache_usage_perc)\{[^}]*\}\s+([0-9.eE+-]+)",
                       re.M)
PT_RE = re.compile(rb'"prompt_tokens":\s*(\d+)')
CT_RE = re.compile(rb'"completion_tokens":\s*(\d+)')


class Usage:
    """Usage numbers from the final SSE chunk (or a JSON body); field order is not assumed."""
    def __init__(self, blob: bytes):
        p, c = PT_RE.findall(blob), CT_RE.findall(blob)
        self.ok = bool(c)
        self.prompt = int(p[-1]) if p else None
        self.completion = int(c[-1]) if c else None


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            user = yaml.safe_load(f) or {}
        for k in ("admission", "reservation", "learned", "breaker"):
            cfg[k].update(user.pop(k, None) or {})
        cfg.update(user)
    if os.environ.get("LIC_POLICY"):
        cfg["policy"] = os.environ["LIC_POLICY"]
    return cfg


class Reject(Exception):
    def __init__(self, code: int, msg: str, reason: str = ""):
        self.code, self.msg, self.reason = code, msg, reason


class Flight:
    """Per-request accounting that must be undone exactly once."""
    __slots__ = ("w", "uncached", "first", "reserve", "batch")

    def __init__(self, w: Worker, uncached: int, reserve: int, batch: bool):
        self.w, self.uncached, self.first, self.reserve, self.batch = w, uncached, False, reserve, batch


class Router:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cfg_rev = 1
        self.workers: dict[str, Worker] = {}
        self.dec = Decider(cfg)
        self.index = self.dec.index
        self.policies = self.dec.policies
        self.cost = self.dec.cost
        self.apply_derived()
        self.cond = asyncio.Condition()
        self.queue_depth: dict[str, int] = {}
        self.batch_inflight = 0
        self.exp = ExperienceWriter(os.environ.get("LIC_DATA_DIR", "/data" if os.path.isdir("/data") else ""))
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(connect=3.0, read=None, write=30.0, pool=None),
                                        limits=httpx.Limits(max_connections=2000, max_keepalive_connections=500))

    def apply_derived(self):
        self.dec.apply_derived()
        for p in PROFILES:
            PROFILE.labels(p).set(1 if p == self.cfg["profile"] else 0)

    @property
    def prod_model(self):
        return self.dec.prod_model

    @property
    def cand_model(self):
        return self.dec.cand_model

    def policy_version(self) -> str:
        return self.dec.policy_version(self.cfg_rev)

    def control_event(self, event: str, **kw):
        self.exp.emit({"type": "control", "event": event, "cfg_rev": self.cfg_rev, **kw})
        EXP.labels("control").inc()

    # ------------------------------------------------------------ discovery
    async def discovery_loop(self):
        static = os.environ.get("LIC_STATIC_WORKERS")
        while True:
            try:
                found = self._static(static) if static else await self._endpointslices()
                await self._apply(found)
            except Exception as e:  # keep the last known set on API errors
                print(f"discovery error: {e!r}", flush=True)
            await asyncio.sleep(self.cfg["discovery_interval_s"])

    @staticmethod
    def _static(spec: str) -> dict[str, Worker]:
        out = {}
        for i, item in enumerate(spec.split(",")):
            pool, url = item.split("=", 1)
            out[f"{pool}-{i}"] = Worker(id=f"{pool}-{i}", url=url.rstrip("/"), pool=pool)
        return out

    async def _endpointslices(self) -> dict[str, Worker]:
        token = open("/var/run/secrets/kubernetes.io/serviceaccount/token").read()
        ca = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
        ns = self.cfg["namespace"]
        out: dict[str, Worker] = {}
        async with httpx.AsyncClient(verify=ca, headers={"Authorization": f"Bearer {token}"}, timeout=5) as k:
            for pool, spec in self.cfg["pools"].items():
                r = await k.get(f"https://kubernetes.default.svc/apis/discovery.k8s.io/v1/namespaces/{ns}/endpointslices",
                                params={"labelSelector": f"kubernetes.io/service-name={spec['service']}"})
                r.raise_for_status()
                for es in r.json()["items"]:
                    port = next((p["port"] for p in es.get("ports") or [] if p.get("name") == "http"), 8000)
                    for ep in es.get("endpoints") or []:
                        if not ep.get("conditions", {}).get("ready"):
                            continue  # readiness probe not passing yet (loading weights, capturing graphs)
                        name = (ep.get("targetRef") or {}).get("name") or ep["addresses"][0]
                        out[name] = Worker(id=name, url=f"http://{ep['addresses'][0]}:{port}", pool=pool)
        return out

    async def _apply(self, found: dict[str, Worker]):
        async with self.cond:
            for wid in list(self.workers):
                if wid not in found:
                    gone = self.workers.pop(wid)
                    self.index.forget_worker(wid)
                    READY.labels(gone.pool, wid).set(0)
                    self.control_event("worker_removed", worker=wid)
                    print(f"worker removed: {wid}", flush=True)
            for wid, w in found.items():
                if wid not in self.workers:
                    self.workers[wid] = w
                    self.control_event("worker_added", worker=wid, pool=w.pool)
                    print(f"worker added: {wid} {w.url} pool={w.pool}", flush=True)
                else:
                    self.workers[wid].url = w.url
                READY.labels(w.pool, wid).set(1)
            self.cond.notify_all()

    # ------------------------------------------------------------ engine scrape (runtime state)
    async def scrape_loop(self):
        while True:
            ws = list(self.workers.values())
            await asyncio.gather(*(self._scrape(w) for w in ws), return_exceptions=True)
            await asyncio.sleep(self.cfg["scrape_interval_s"])

    async def _scrape(self, w: Worker):
        try:
            r = await self.client.get(w.url + "/metrics", timeout=1.0)
            r.raise_for_status()
            vals = {"vllm:num_requests_running": 0.0, "vllm:num_requests_waiting": 0.0, "vllm:kv_cache_usage_perc": 0.0}
            for name, v in METRIC_RE.findall(r.text):
                vals[name] += float(v)
            w.engine = {"running": int(vals["vllm:num_requests_running"]), "waiting": int(vals["vllm:num_requests_waiting"]),
                        "kv_usage": round(vals["vllm:kv_cache_usage_perc"], 4), "ts": time.monotonic(), "wall": now_ts(),
                        "fails": 0}
        except Exception:
            fails = w.engine.get("fails", 0) + 1
            w.engine = {**w.engine, "fails": fails}
            if fails == self.cfg["breaker"]["scrape_fail_eject"]:
                await self.fail(w, "scrape")

    # ------------------------------------------------------------ reactive circuit breaker
    async def fail(self, w: Worker, reason: str):
        b = self.cfg["breaker"]
        w.fail_streak += 1
        cool = min(b["max_s"], b["base_s"] * 2 ** (w.fail_streak - 1))
        w.fail_until = time.monotonic() + cool
        EJECT.labels(w.id, reason).inc()
        self.control_event("eject", worker=w.id, reason=reason, cooldown_s=cool, streak=w.fail_streak)
        print(f"eject {w.id} for {cool:.1f}s ({reason}, streak {w.fail_streak})", flush=True)

    @staticmethod
    def ok(w: Worker):
        w.fail_streak = 0

    # ------------------------------------------------------------ admission + pick
    def _pool_for(self, ctx: RequestCtx) -> str:
        long_pool = self.cfg.get("long_pool")
        if long_pool and ctx.prompt_tokens_est >= self.cfg["long_prompt_tokens"]:
            if any(w.pool == long_pool for w in self.workers.values()):
                return long_pool
        return next(iter(self.cfg["pools"]))

    def reserve_for(self, ctx: RequestCtx) -> int:
        return self.dec.reserve_for(ctx)

    def _filter(self, ctx: RequestCtx, pool: str, exclude: set[str]):
        return self.dec.filter(self.workers.values(), ctx, pool, exclude)

    def _decide(self, ctx: RequestCtx, cands: list[Worker]):
        return self.dec.decide(ctx, cands)

    def snapshot(self, cands: list[Worker], ctx: RequestCtx) -> tuple[list[dict], float]:
        snap, fmax = [], 0.0
        for w in cands:
            e = w.engine
            fmax = max(fmax, e.get("wall", 0.0))
            snap.append({"id": w.id, "inflight": w.inflight, "inflight_tokens": w.inflight_tokens,
                         "prefill_pending": w.prefill_pending, "decode_active": w.decode_active,
                         "reserved_kv": w.reserved_kv, "running": e.get("running"), "waiting": e.get("waiting"),
                         "kv_usage": e.get("kv_usage"), "engine_age_s": round(time.monotonic() - e["ts"], 3) if "ts" in e else None,
                         "overlap_blocks": self.index.overlap_blocks(ctx.block_hashes, w.id)})
        return snap, fmax

    async def acquire(self, ctx: RequestCtx, pool: str, exclude: set[str]) -> tuple[Flight, dict]:
        adm = self.cfg["admission"]
        t0 = time.monotonic()
        async with self.cond:
            if ctx.priority == "batch" and adm["max_batch_inflight"] > 0 and self.batch_inflight >= adm["max_batch_inflight"]:
                REJECT.labels(pool, "batch_cap").inc()
                raise Reject(429, "batch capacity in use, retry later", "batch_cap")
            depth = self.queue_depth.get(pool, 0)
            cands, filtered = self._filter(ctx, pool, exclude)
            if not cands and adm["max_queue"] > 0 and depth >= adm["max_queue"]:
                REJECT.labels(pool, "queue_full").inc()
                raise Reject(429, "router queue full", "queue_full")
            self.queue_depth[pool] = depth + 1
            QDEPTH.labels(pool).set(self.queue_depth[pool])
            try:
                while True:
                    cands, filtered = self._filter(ctx, pool, exclude)
                    if cands:
                        break
                    left = adm["queue_timeout_s"] - (time.monotonic() - t0)
                    if left <= 0:
                        REJECT.labels(pool, "queue_timeout").inc()
                        raise Reject(503, "no worker became available before the queue timeout", "queue_timeout")
                    try:
                        await asyncio.wait_for(self.cond.wait(), timeout=min(left, 1.0))
                    except asyncio.TimeoutError:
                        pass  # breaker cooldowns expire without a notify: re-check every second
                d0 = time.perf_counter()
                snap, fmax = self.snapshot(cands, ctx)
                w, info = self._decide(ctx, cands)
                DECISION.observe(time.perf_counter() - d0)
                ov = info.get("overlap_blocks", self.index.overlap_blocks(ctx.block_hashes, w.id))
                OVERLAP.labels(pool).observe(ov)
                tok_per_block = max(1, ctx.prompt_tokens_est * 256 // max(1, len(ctx.prompt_text)))
                uncached = max(0, ctx.prompt_tokens_est - ov * tok_per_block)
                self.index.record(ctx.block_hashes, w.id)
                w.inflight += 1
                w.inflight_tokens += ctx.prompt_tokens_est + ctx.max_tokens
                w.prefill_pending += uncached
                w.reserved_kv += ctx.reserve_tokens
                w.served += 1
                if ctx.priority == "batch":
                    self.batch_inflight += 1
                INFLIGHT.labels(pool, w.id).set(w.inflight)
                RESERVED.labels(pool, w.id).set(w.reserved_kv)
                ARM.labels(info["arm"], info["draw"]).inc()
            finally:
                self.queue_depth[pool] -= 1
                QDEPTH.labels(pool).set(self.queue_depth[pool])
        QWAIT.labels(pool).observe(time.monotonic() - t0)
        decision = {"type": "decision", "request_id": ctx.request_id, "tag": ctx.tag, "attempt": len(exclude),
                    "decision_ts": now_ts(), "feature_max_ts": fmax, "queue_wait_s": round(time.monotonic() - t0, 4),
                    "policy": self.cfg["policy"], "policy_version": self.policy_version(), "cfg_rev": self.cfg_rev,
                    "pool": pool, "request": {"isl_est": ctx.prompt_tokens_est, "ceiling": ctx.max_tokens, "task": ctx.task,
                                              "priority": ctx.priority, "session": bool(ctx.session),
                                              "blocks": len(ctx.block_hashes), "reserve": ctx.reserve_tokens},
                    "candidates": snap, "filtered": filtered, "action": {"worker": w.id, "arm": info["arm"]},
                    "dist": info["dist"], "propensity": info["propensity"], "draw": info["draw"],
                    "x": info.get("x"), "cost": {"total": info.get("cost_ms"), "terms": info.get("terms")},
                    "shadow": {"arm": info["shadow_arm"], "version": info["shadow_version"]} if "shadow_arm" in info else None}
        self.exp.emit(decision)
        EXP.labels("decision").inc()
        return Flight(w, uncached, ctx.reserve_tokens, ctx.priority == "batch"), decision

    async def first_byte(self, fl: Flight):
        if not fl.first:
            fl.first = True
            fl.w.prefill_pending -= fl.uncached
            fl.w.decode_active += 1

    async def release(self, fl: Flight, ctx: RequestCtx):
        w = fl.w
        async with self.cond:
            w.inflight -= 1
            w.inflight_tokens -= ctx.prompt_tokens_est + ctx.max_tokens
            if fl.first:
                w.decode_active -= 1
            else:
                w.prefill_pending -= fl.uncached
            w.reserved_kv -= fl.reserve
            if fl.batch:
                self.batch_inflight -= 1
            INFLIGHT.labels(w.pool, w.id).set(w.inflight)
            RESERVED.labels(w.pool, w.id).set(w.reserved_kv)
            self.cond.notify_all()

    def outcome(self, ctx: RequestCtx, **kw):
        self.exp.emit({"type": "outcome", "request_id": ctx.request_id, "tag": ctx.tag, "end_ts": now_ts(), **kw})
        EXP.labels("outcome").inc()


def request_ctx(body: dict, headers, chars_per_token: float = 4.0) -> RequestCtx:
    if "messages" in body:
        parts = []
        for m in body["messages"]:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            parts.append(f"{m.get('role')}:{c}\n")
        text = "".join(parts)
    else:
        p = body.get("prompt", "")
        text = p if isinstance(p, str) else json.dumps(p)
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
    return RequestCtx(
        prompt_text=text,
        prompt_tokens_est=max(1, int(len(text) / max(0.5, chars_per_token))),  # the engine reports the real count
        max_tokens=max_tokens,
        session=headers.get("x-session-id") or body.get("user"),
        priority=headers.get("x-priority", "interactive"),
        block_hashes=block_hashes(text),
        pin=headers.get("x-lic-pin-worker"),
        request_id=headers.get("x-request-id") or uuid.uuid4().hex,
        task=headers.get("x-task-type", "chat"),
        tag=headers.get("x-lic-tag", ""),
    )


router: Router | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global router
    # Every proxied stream holds two sockets (client + worker). The container's soft limit is
    # 1024, which the first overload test exhausted ("Too many open files"); raise it to hard.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    router = Router(load_config())
    tasks = [asyncio.create_task(router.discovery_loop()), asyncio.create_task(router.scrape_loop())]
    t = router.exp.start()
    if t:
        tasks.append(t)
    print(f"lic-router up, policy={router.cfg['policy']} pools={list(router.cfg['pools'])} "
          f"experience={'on' if router.exp.enabled else 'off'}", flush=True)
    yield
    for t in tasks:
        t.cancel()
    await router.client.aclose()


app = FastAPI(title="lic-router", lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    return {"ok": True, "workers": len(router.workers)}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models")
async def models():
    ws = list(router.workers.values())
    if not ws:
        return JSONResponse({"error": "no ready workers"}, status_code=503)
    r = await router.client.get(random.choice(ws).url + "/v1/models")
    return Response(r.content, status_code=r.status_code, media_type="application/json")


@app.get("/admin/state")
async def state():
    c = router.cfg
    return {
        "policy": c["policy"], "profile": c["profile"], "policy_version": router.policy_version(), "cfg_rev": router.cfg_rev,
        "admission": c["admission"], "long_pool": c.get("long_pool"),
        "reservation": {k: v for k, v in c["reservation"].items()},
        "learned": {"mode": c["learned"]["mode"], "canary_fraction": c["learned"]["canary_fraction"],
                    "production": router.prod_model.version,
                    "candidate": router.cand_model.version if router.cand_model else None},
        "service_model": router.cost.model.service, "configured_service_model": c.get("service_model") or {},
        "isl_chars_per_token": c["isl_chars_per_token"],
        "queue_depth": router.queue_depth,
        "experience": {"enabled": router.exp.enabled, "written": router.exp.written, "dropped": router.exp.dropped},
        "workers": [{"id": w.id, "pool": w.pool, "url": w.url, "inflight": w.inflight,
                     "inflight_tokens": w.inflight_tokens, "prefill_pending": w.prefill_pending,
                     "decode_active": w.decode_active, "reserved_kv": w.reserved_kv, "served": w.served,
                     "engine": {k: v for k, v in w.engine.items() if k not in ("ts",)},
                     "fail_streak": w.fail_streak,
                     "cooling_down": w.fail_until > time.monotonic()} for w in router.workers.values()],
        "prefix_index_blocks": len(router.index.map),
    }


SETTABLE = ("policy", "profile", "long_pool", "long_prompt_tokens", "service_model", "isl_chars_per_token")
NESTED = ("admission", "reservation", "learned", "breaker")


@app.post("/admin/config")
async def set_config(req: Request):
    """Online change, no restart: {"policy": "cost"}, {"profile": "KV_LOCALITY"},
    {"admission": {"max_queue": 64}}, {"reservation": {"mode": "quantile"}}, {"learned": {"mode": "shadow"}}.
    The x-lic-actor header (operator / adaptive-controller / reconciler) is written to the control log."""
    body = await req.json()
    if "policy" in body and body["policy"] not in router.policies:
        return JSONResponse({"error": f"unknown policy; choose from {sorted(router.policies)}"}, status_code=400)
    if "profile" in body and body["profile"] not in PROFILES:
        return JSONResponse({"error": f"unknown profile; choose from {sorted(PROFILES)}"}, status_code=400)
    if (body.get("reservation") or {}).get("mode", "off") not in ("off", "ceiling", "quantile"):
        return JSONResponse({"error": "reservation.mode must be off|ceiling|quantile"}, status_code=400)
    if (body.get("learned") or {}).get("mode", "off") not in ("off", "shadow", "canary"):
        return JSONResponse({"error": "learned.mode must be off|shadow|canary"}, status_code=400)
    async with router.cond:
        for k in SETTABLE:
            if k in body:
                router.cfg[k] = body[k]
        for k in NESTED:
            if body.get(k):
                router.cfg[k].update(body[k])
        if body.get("reset_index"):
            router.index.map.clear()
        router.cfg_rev += 1
        router.apply_derived()
        router.cond.notify_all()
    summary = {k: (v if k != "learned" else {kk: (vv.get("version") if isinstance(vv, dict) else vv) for kk, vv in v.items()})
               for k, v in body.items()}
    router.control_event("config_change", actor=req.headers.get("x-lic-actor", "operator"), change=summary,
                         policy_version=router.policy_version())
    return await state()


@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def proxy(req: Request):
    body = await req.json()
    ctx = request_ctx(body, req.headers, router.cfg["isl_chars_per_token"])
    ctx.reserve_tokens = router.reserve_for(ctx)
    # Lab device for Stage 7: the client declares a ceiling (max_tokens) like a real client, and
    # the load generator tells the router the true output length out of band so vLLM produces
    # exactly that many tokens. The router applies it to the forwarded body only; ctx (the
    # decision features) was built before and never sees it.
    sim_osl = req.headers.get("x-lic-sim-output-tokens")
    if sim_osl:
        body["max_tokens"] = min(int(sim_osl), ctx.max_tokens)
        body["ignore_eos"] = True
    pool = router._pool_for(ctx)
    if ctx.pin and ctx.pin in router.workers:
        pool = router.workers[ctx.pin].pool
    path = req.url.path
    stream = bool(body.get("stream"))
    if stream:
        body.setdefault("stream_options", {})["include_usage"] = True  # meter tokens at the gateway
    tried: set[str] = set()
    t_arrive = time.monotonic()

    for attempt in range(2):
        try:
            fl, dec = await router.acquire(ctx, pool, tried)
        except Reject as e:
            REQS.labels(pool, "-", router.cfg["policy"], str(e.code)).inc()
            router.exp.emit({"type": "decision", "request_id": ctx.request_id, "tag": ctx.tag, "attempt": attempt,
                             "decision_ts": now_ts(), "feature_max_ts": 0.0, "policy": router.cfg["policy"], "policy_version": router.policy_version(),
                             "pool": pool, "request": {"isl_est": ctx.prompt_tokens_est, "ceiling": ctx.max_tokens,
                                                       "task": ctx.task, "priority": ctx.priority, "reserve": ctx.reserve_tokens},
                             "action": None, "reject_reason": e.reason})
            router.outcome(ctx, status=e.code, reason=e.reason, attempt=attempt, e2e_s=round(time.monotonic() - t_arrive, 4),
                           sim_osl=int(sim_osl) if sim_osl else None)
            return JSONResponse({"error": {"message": e.msg, "type": "overloaded"}}, status_code=e.code,
                                headers={"Retry-After": "1", "x-request-id": ctx.request_id})
        w = fl.w
        queue_ms = int((time.monotonic() - t_arrive) * 1000)
        hdrs = {"x-lic-worker": w.id, "x-lic-pool": pool, "x-lic-policy": router.cfg["policy"],
                "x-lic-queue-ms": str(queue_ms), "x-lic-arm": dec["action"]["arm"], "x-request-id": ctx.request_id}
        try:
            upstream_req = router.client.build_request("POST", w.url + path, json=body)
            t_send = time.monotonic()
            resp = await router.client.send(upstream_req, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            # nothing reached the client yet, so retrying elsewhere is safe
            await router.fail(w, "connect")
            await router.release(fl, ctx)
            tried.add(w.id)
            RETRY.labels(pool).inc()
            REQS.labels(pool, w.id, router.cfg["policy"], "connect_error").inc()
            router.outcome(ctx, worker=w.id, status="connect_error", attempt=attempt)
            print(f"connect error to {w.id}: {e!r}; retrying", flush=True)
            continue
        except Exception as e:  # died before response headers: nothing reached the client, retry elsewhere
            await router.fail(w, "upstream_error")
            await router.release(fl, ctx)
            tried.add(w.id)
            RETRY.labels(pool).inc()
            REQS.labels(pool, w.id, router.cfg["policy"], "upstream_error").inc()
            router.outcome(ctx, worker=w.id, status="upstream_error", attempt=attempt)
            print(f"upstream error from {w.id}: {e!r}; retrying", flush=True)
            continue

        if not stream or resp.status_code != 200:
            try:
                content = await resp.aread()
            finally:
                await resp.aclose()
                await router.release(fl, ctx)
            ttft = time.monotonic() - t_send
            TTFT.labels(pool).observe(ttft)
            REQS.labels(pool, w.id, router.cfg["policy"], str(resp.status_code)).inc()
            if resp.status_code >= 500:
                await router.fail(w, f"http_{resp.status_code}")
            else:
                router.ok(w)
            u = Usage(content)
            router.outcome(ctx, worker=w.id, status=resp.status_code, attempt=attempt, ttft_s=round(ttft, 4),
                           e2e_s=round(time.monotonic() - t_arrive, 4), queue_s=queue_ms / 1000,
                           prompt_tokens=u.prompt, completion_tokens=u.completion,
                           sim_osl=int(sim_osl) if sim_osl else None)
            return Response(content, status_code=resp.status_code, media_type="application/json", headers=hdrs)

        async def relay(resp=resp, fl=fl, w=w, t_send=t_send, attempt=attempt):
            code = "200"
            t_first = None
            tail = b""
            nbytes = 0
            try:
                async for chunk in resp.aiter_raw():
                    if t_first is None:
                        t_first = time.monotonic()
                        TTFT.labels(pool).observe(t_first - t_send)
                        await router.first_byte(fl)
                    nbytes += len(chunk)
                    tail = (tail + chunk)[-4096:]
                    yield chunk
            except asyncio.CancelledError:
                code = "client_cancel"  # client went away: closing resp aborts the request in vLLM
                raise
            except httpx.HTTPError as e:
                code = "upstream_cut"   # the worker died mid-stream: the client sees a truncated answer
                print(f"stream from {w.id} cut: {e!r}", flush=True)
            finally:
                await resp.aclose()
                await router.release(fl, ctx)
                REQS.labels(pool, w.id, router.cfg["policy"], code).inc()
                u = Usage(tail)
                if code == "upstream_cut" or (code == "200" and not u.ok):
                    code = "upstream_cut"
                    await router.fail(w, "stream_cut")
                elif code == "200":
                    router.ok(w)
                t_end = time.monotonic()
                ct = u.completion
                router.outcome(ctx, worker=w.id, status=code, attempt=attempt, ttft_s=round(t_first - t_send, 4) if t_first else None,
                               e2e_s=round(t_end - t_arrive, 4), queue_s=queue_ms / 1000,
                               tpot_s=round((t_end - t_first) / max(1, ct - 1), 5) if (t_first and ct) else None,
                               prompt_tokens=u.prompt, completion_tokens=ct,
                               sim_osl=int(sim_osl) if sim_osl else None)

        return StreamingResponse(relay(), status_code=200, media_type="text/event-stream", headers=hdrs)

    REQS.labels(pool, "-", router.cfg["policy"], "502").inc()
    router.outcome(ctx, status=502, reason="all_connect_failed", attempt=2)
    return JSONResponse({"error": {"message": "all workers failed to connect"}}, status_code=502)
