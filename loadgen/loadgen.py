#!/usr/bin/env python3
"""Reproducible workload client for the local inference cloud.

  python loadgen.py run W1 --rate 4 --duration 60 --out results/w1.jsonl
  python loadgen.py run W4 --concurrency 16 --num 400 --tag rr
  python loadgen.py summary results/*.jsonl [--slo-ttft 1.0 --slo-tpot 0.05]

Arrivals are open-loop (Poisson at --rate req/s; a slow server does not slow the client down,
which is how real traffic behaves and the only way to see overload) or closed-loop
(--concurrency N users sending back to back). Every request is logged to JSONL with its
timestamps, so any statistic can be recomputed later.

Prompts are random common words, about 1 token each with the Qwen tokenizer; the real
prompt_tokens count comes back in the usage chunk and is logged.
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import math
import os
import random
import resource
import statistics
import sys
import time
from dataclasses import dataclass, field

import httpx

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue side "
         "kind head house service friend father power hour game line end member law car city community name "
         "president team minute idea kid body information back parent face others level office door health person "
         "art war history party result change morning reason research girl guy moment air teacher force education").split()


@dataclass
class Workload:
    name: str
    desc: str
    input_tokens: list[tuple[int, float]]          # (length, weight)
    output_tokens: list[tuple[int, float]]
    shared_prefix_tokens: int = 0                  # system prompt length
    n_prefixes: int = 1                            # distinct system prompts
    sessions: int = 0                              # >0: multi-turn sessions with growing history
    turns: int = 1
    priority: str = "interactive"
    burst: tuple[float, float, float] | None = None  # (start_s, length_s, rate multiplier)
    # evolution lab: task-typed requests. Each task: (name, weight, isl, osl_median, osl_sigma, ceiling).
    # The client declares the ceiling as max_tokens (what a real client does) and sends the true
    # output length out of band (x-lic-sim-output-tokens), drawn from a lognormal per task.
    tasks: list[tuple[str, float, int, int, float, int]] | None = None


WORKLOADS = {
    "W1": Workload("W1", "short interactive", [(256, 1)], [(128, 1)]),
    "W2": Workload("W2", "long prefill (1K/4K/7K prompts, short output)", [(1024, 1), (4096, 1), (7000, 1)], [(32, 1)]),
    "W3": Workload("W3", "decode heavy", [(128, 1)], [(1024, 1)]),
    "W4": Workload("W4", "agent sessions: shared system prompt + growing history", [(120, 1)], [(96, 1)],
                   shared_prefix_tokens=1500, n_prefixes=4, sessions=48, turns=6),
    "W4L": Workload("W4L", "long agent sessions: 8 system prompts, history grows to ~4K tokens/session",
                    [(300, 1)], [(160, 1)], shared_prefix_tokens=800, n_prefixes=8, sessions=48, turns=8),
    "HOT": Workload("HOT", "one hot 2K-token system prompt shared by every request", [(100, 1)], [(64, 1)],
                    shared_prefix_tokens=2000, n_prefixes=1),
    "W5": Workload("W5", "burst: 4x arrival rate for 20s", [(512, 1)], [(128, 1)], burst=(20, 20, 4.0)),
    "W6": Workload("W6", "mixed: 90% short chat + 10% 6K-token documents", [(256, 0.9), (6000, 0.1)], [(128, 1)]),
    "BATCH": Workload("BATCH", "offline summarisation: long prompts, batch priority", [(6000, 1)], [(256, 1)],
                      priority="batch"),
    # ---- evolution lab ----
    "MIX": Workload("MIX", "task mix with unknown output lengths (ceiling declared, true OSL lognormal)", [(256, 1)], [(128, 1)],
                    tasks=[("chat", 0.50, 256, 120, 0.6, 1024), ("summarize", 0.15, 3000, 180, 0.4, 512),
                           ("code", 0.20, 400, 450, 0.5, 1536), ("extract", 0.15, 1500, 40, 0.5, 256)]),
    "PD": Workload("PD", "prefill-heavy (6K in / 16 out) mixed with decode-heavy (128 in / 768 out)", [(256, 1)], [(128, 1)],
                   tasks=[("summarize", 0.5, 6000, 16, 0.0, 16), ("code", 0.5, 128, 768, 0.0, 768)]),
    "HOTMIX": Workload("HOTMIX", "8 hot 2K-token system prompts, short chat on top", [(100, 1)], [(64, 1)],
                       shared_prefix_tokens=2000, n_prefixes=8,
                       tasks=[("chat", 1.0, 100, 64, 0.0, 64)]),
}


def words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def pick(rng: random.Random, dist: list[tuple[int, float]]) -> int:
    return rng.choices([v for v, _ in dist], weights=[w for _, w in dist])[0]


class Client:
    def __init__(self, url: str, model: str, out, tag: str, timeout: float, pin: str | None = None):
        self.url, self.model, self.out, self.tag, self.pin = url.rstrip("/"), model, out, tag, pin
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5.0),
                                      limits=httpx.Limits(max_connections=4000, max_keepalive_connections=1000))
        self.t0 = time.monotonic()
        self.n_done = 0

    async def chat(self, messages, max_tokens, rid, session=None, priority="interactive", workload="",
                   klass="short", task=None, true_osl=None) -> str:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                "temperature": 0.0, "ignore_eos": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}}
        headers = {"x-priority": priority, "x-lic-tag": self.tag, "x-request-id": f"{self.tag}-{rid}-{os.getpid()}"}
        if task:
            headers["x-task-type"] = task
        if true_osl is not None:
            headers["x-lic-sim-output-tokens"] = str(true_osl)
        if session:
            headers["x-session-id"] = session
        if self.pin:
            headers["x-lic-pin-worker"] = self.pin
        rec = {"id": rid, "tag": self.tag, "workload": workload, "session": session, "class": klass,
               "max_tokens": true_osl if true_osl is not None else max_tokens, "task": task, "ceiling": max_tokens,
               "t_start": time.monotonic() - self.t0, "status": None}
        text, gaps = [], []
        t_start = time.monotonic()
        t_first = t_prev = None
        try:
            async with self.http.stream("POST", self.url + "/v1/chat/completions", json=body, headers=headers) as r:
                rec["status"] = r.status_code
                rec["worker"] = r.headers.get("x-lic-worker")
                rec["queue_ms"] = int(r.headers.get("x-lic-queue-ms", 0))
                rec["arm"] = r.headers.get("x-lic-arm")
                if r.status_code != 200:
                    rec["error"] = (await r.aread()).decode()[:200]
                else:
                    async for line in r.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        d = json.loads(line[6:])
                        if d.get("usage"):
                            rec["prompt_tokens"] = d["usage"]["prompt_tokens"]
                            rec["completion_tokens"] = d["usage"]["completion_tokens"]
                        for ch in d.get("choices") or []:
                            piece = (ch.get("delta") or {}).get("content")
                            if piece:
                                now = time.monotonic()
                                if t_first is None:
                                    t_first = now
                                else:
                                    gaps.append(now - t_prev)
                                t_prev = now
                                text.append(piece)
        except (httpx.HTTPError, asyncio.TimeoutError) as e:
            rec["status"] = rec["status"] or "client_error"
            rec["error"] = repr(e)[:200]
        t_end = time.monotonic()
        rec["e2e"] = t_end - t_start
        if t_first is not None:
            rec["ttft"] = t_first - t_start
            n = rec.get("completion_tokens") or (len(gaps) + 1)
            rec["tpot"] = (t_prev - t_first) / max(1, n - 1)
            rec["itl_max"] = max(gaps) if gaps else 0.0
            rec["itl_p99"] = sorted(gaps)[int(0.99 * (len(gaps) - 1))] if gaps else 0.0
        self.out.write(json.dumps(rec) + "\n")
        self.out.flush()
        self.n_done += 1
        return "".join(text)


async def run(args):
    wl = WORKLOADS[args.workload]
    if args.burst:
        start, length, mult = (float(x) for x in args.burst.split(","))
        wl = Workload(**{**wl.__dict__, "burst": (start, length, mult)})
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # every open stream is a socket; the default soft limit (1024) caps the client at ~1000
    # concurrent requests and shows up as ConnectError, not as server overload
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    out = open(args.out, "a")
    tag = args.tag or args.workload
    cl = Client(args.url, args.model, out, tag, args.timeout, pin=args.pin)
    before = await engine_counters(args.url)
    # system prompts depend on --seed: give each A/B arm its own seed so no arm starts with a
    # cache warmed by the previous one
    prefixes = [words(random.Random(args.seed * 1000 + i), wl.shared_prefix_tokens) for i in range(wl.n_prefixes)]
    stop_at = time.monotonic() + args.duration if args.duration else None
    tasks: set[asyncio.Task] = set()
    counter = {"n": 0}

    def budget_left() -> bool:
        if args.num and counter["n"] >= args.num:
            return False
        return not (stop_at and time.monotonic() >= stop_at)

    def single_request() -> asyncio.Task:
        i = counter["n"]
        counter["n"] += 1
        r = random.Random(args.seed * 1_000_003 + i)
        msgs = []
        if wl.shared_prefix_tokens:
            msgs.append({"role": "system", "content": prefixes[r.randrange(len(prefixes))]})
        if wl.tasks:
            name, _, isl, med, sigma, ceiling = r.choices(wl.tasks, weights=[t[1] for t in wl.tasks])[0]
            osl = max(1, min(ceiling, int(round(med * math.exp(sigma * r.gauss(0, 1))))))
            msgs.append({"role": "user", "content": f"[{i}] " + words(r, isl)})
            return asyncio.create_task(cl.chat(msgs, ceiling, i, priority=wl.priority, workload=wl.name,
                                               klass="long" if isl >= 3000 else "short", task=name, true_osl=osl))
        n_in = pick(r, wl.input_tokens)
        msgs.append({"role": "user", "content": f"[{i}] " + words(r, n_in)})
        return asyncio.create_task(cl.chat(msgs, pick(r, wl.output_tokens), i, priority=wl.priority, workload=wl.name,
                                           klass="long" if n_in >= 3000 else "short"))

    async def session_loop(sid: int):
        r = random.Random(args.seed * 7919 + sid)
        msgs = [{"role": "system", "content": prefixes[sid % len(prefixes)]}]
        for turn in range(wl.turns):
            if not budget_left():
                return
            counter["n"] += 1
            msgs.append({"role": "user", "content": f"[s{sid}t{turn}] " + words(r, pick(r, wl.input_tokens))})
            reply = await cl.chat(msgs, pick(r, wl.output_tokens), f"s{sid}t{turn}", session=f"sess-{sid}",
                                  priority=wl.priority, workload=wl.name)
            msgs.append({"role": "assistant", "content": reply or "ok"})
            await asyncio.sleep(r.expovariate(1 / args.think_time) if args.think_time else 0)

    progress = asyncio.create_task(report_progress(cl, counter))
    if wl.sessions:
        # sessions start staggered; --concurrency caps how many are active at once
        sem = asyncio.Semaphore(args.concurrency or wl.sessions)

        async def gated(sid):
            async with sem:
                await session_loop(sid)
        n_sessions = args.sessions or wl.sessions
        for sid in range(n_sessions):
            tasks.add(asyncio.create_task(gated(sid)))
            await asyncio.sleep(0.05)
    elif args.rate or args.rate_schedule:
        t_begin = time.monotonic()
        sched = sorted((float(a), float(b)) for a, b in (x.split(":") for x in args.rate_schedule.split(","))) \
            if args.rate_schedule else None
        while budget_left():
            rate = args.rate
            if sched:
                el = time.monotonic() - t_begin
                rate = [r_ for t_, r_ in sched if t_ <= el][-1] if any(t_ <= el for t_, _ in sched) else sched[0][1]
            if wl.burst:
                el = time.monotonic() - t_begin
                if wl.burst[0] <= el < wl.burst[0] + wl.burst[1]:
                    rate *= wl.burst[2]
            tasks.add(single_request())
            await asyncio.sleep(rng.expovariate(rate))
    else:
        conc = args.concurrency or 1

        async def user():
            while budget_left():
                await single_request()
        tasks.update(asyncio.create_task(user()) for _ in range(conc))
    await asyncio.gather(*tasks)
    progress.cancel()
    out.close()
    await cl.http.aclose()
    print(f"\nwrote {cl.n_done} records to {args.out}", file=sys.stderr)
    if before is not None:
        await asyncio.sleep(11)  # two Prometheus scrapes, so the last requests are counted
        after = await engine_counters(args.url)
        if after:
            delta = {k: after[k] - before.get(k, 0) for k in after}
            side = args.out + ".engine.json"
            data = json.load(open(side)) if os.path.exists(side) else {}
            data[tag] = delta
            json.dump(data, open(side, "w"), indent=1)
    if not args.quiet:
        summarize([args.out], args.slo_ttft, args.slo_tpot, tag=args.tag or args.workload)


async def report_progress(cl: Client, counter):
    while True:
        await asyncio.sleep(5)
        el = time.monotonic() - cl.t0
        print(f"\r  t={el:5.0f}s sent={counter['n']} done={cl.n_done}", end="", file=sys.stderr, flush=True)


ENGINE_COUNTERS = {
    "prefix_queries": "sum(vllm:prefix_cache_queries_total)",
    "prefix_hits": "sum(vllm:prefix_cache_hits_total)",
    "prompt_tokens": "sum(vllm:prompt_tokens_total)",
    "preemptions": "sum(vllm:num_preemptions_total)",
    "router_rejected": "sum(lic_router_rejected_total) or vector(0)",
    "generation_tokens": "sum(vllm:generation_tokens_total)",
}


async def engine_counters(url: str) -> dict | None:
    """Fleet-wide engine counters from Prometheus (behind the same gateway), or None."""
    out = {}
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            for k, q in ENGINE_COUNTERS.items():
                r = await c.get(url.rstrip("/") + "/prometheus/api/v1/query", params={"query": q})
                res = r.json()["data"]["result"]
                out[k] = float(res[0]["value"][1]) if res else 0.0
    except Exception:
        return None
    return out


# ------------------------------------------------------------------ analysis
def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f, c = math.floor(k), math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(paths, slo_ttft, slo_tpot, tag=None, as_json=False, klass=None, per_worker=False):
    recs, engine = [], {}
    for p in paths:
        for path in glob.glob(p):
            with open(path) as f:
                recs.extend(json.loads(l) for l in f if l.strip())
            if os.path.exists(path + ".engine.json"):
                engine.update(json.load(open(path + ".engine.json")))
    if tag:
        recs = [r for r in recs if r.get("tag") == tag]
    if klass:
        recs = [r for r in recs if r.get("class", "short") == klass]
    if not recs:
        print("no records")
        return {}
    # ignore_eos=True, so a complete answer has exactly max_tokens tokens; fewer means the stream
    # was cut (worker killed mid-request) even though the HTTP status was 200
    cut = [r for r in recs if r.get("status") == 200 and r.get("completion_tokens", 0) < r.get("max_tokens", 0)]
    ok = [r for r in recs if r.get("status") == 200 and "ttft" in r and r not in cut]
    span = max(r["t_start"] + r["e2e"] for r in recs) - min(r["t_start"] for r in recs)
    good = [r for r in ok if r["ttft"] <= slo_ttft and r["tpot"] <= slo_tpot]
    codes: dict[str, int] = {}
    for r in recs:
        codes[str(r.get("status"))] = codes.get(str(r.get("status")), 0) + 1
    workers: dict[str, int] = {}
    for r in ok:
        workers[r.get("worker") or "-"] = workers.get(r.get("worker") or "-", 0) + 1
    s = {
        "tag": tag or ",".join(sorted({r["tag"] for r in recs})),
        "requests": len(recs), "ok": len(ok), "truncated": len(cut), "codes": codes, "span_s": round(span, 1),
        "req_per_s": round(len(ok) / span, 2) if span else 0,
        "out_tok_per_s": round(sum(r.get("completion_tokens", 0) for r in ok) / span, 1) if span else 0,
        "prompt_tokens_mean": round(statistics.mean(r.get("prompt_tokens", 0) for r in ok), 0) if ok else 0,
        "goodput_req_per_s": round(len(good) / span, 2) if span else 0,
        "slo_attainment": round(len(good) / len(recs), 3),
        "slo": {"ttft_s": slo_ttft, "tpot_s": slo_tpot},
        "queue_ms_p99": pct([r.get("queue_ms", 0) for r in ok], 99),
        "workers": dict(sorted(workers.items())),
        "load_skew": round(max(workers.values()) / statistics.mean(workers.values()), 2) if workers else None,
    }
    eng = engine.get(tag) if tag else None
    if eng:
        s["engine"] = {"prefix_hit_rate": round(eng["prefix_hits"] / eng["prefix_queries"], 3) if eng["prefix_queries"] else None,
                       "prompt_tokens": int(eng["prompt_tokens"]), "cached_tokens": int(eng["prefix_hits"]),
                       "preemptions": int(eng["preemptions"]), "router_rejected": int(eng["router_rejected"])}
    if klass:
        s["tag"] = f"{s['tag']} [{klass}]"
    for name in ("ttft", "tpot", "e2e", "itl_max"):
        xs = [r[name] for r in ok if name in r]
        s[name] = {k: round(pct(xs, q), 4) for k, q in (("p50", 50), ("p95", 95), ("p99", 99))}
    if as_json:
        print(json.dumps(s))
        return s
    print(f"\n== {s['tag']}: {s['ok']}/{s['requests']} ok, {s['truncated']} truncated, codes {s['codes']}, {s['span_s']}s")
    print(f"   throughput {s['req_per_s']} req/s, {s['out_tok_per_s']} out tok/s, mean prompt {s['prompt_tokens_mean']} tok")
    print(f"   goodput {s['goodput_req_per_s']} req/s  (SLO TTFT<={slo_ttft}s, TPOT<={slo_tpot}s; attainment {s['slo_attainment']:.1%})")
    for name, unit in (("ttft", "s"), ("tpot", "s"), ("e2e", "s"), ("itl_max", "s")):
        v = s[name]
        print(f"   {name:8s} p50 {v['p50']:.3f}{unit}  p95 {v['p95']:.3f}{unit}  p99 {v['p99']:.3f}{unit}")
    print(f"   router queue p99 {s['queue_ms_p99']:.0f} ms; per worker {s['workers']} (skew {s['load_skew']})")
    if per_worker:
        for w in sorted(workers):
            rs = [r for r in ok if (r.get("worker") or "-") == w]
            print(f"     {w:40s} n={len(rs):4d}  ttft p50 {pct([r['ttft'] for r in rs], 50):.3f}s"
                  f"  tpot p50 {pct([r['tpot'] for r in rs], 50) * 1000:.1f}ms  p99 {pct([r['tpot'] for r in rs], 99) * 1000:.1f}ms")
    if "engine" in s:
        e = s["engine"]
        print(f"   engine: prefix hit rate {e['prefix_hit_rate']}, cached {e['cached_tokens']}/{e['prompt_tokens']} prompt tokens,"
              f" preemptions {e['preemptions']}, router rejected {e['router_rejected']}")
    return s


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("workload", choices=sorted(WORKLOADS))
    r.add_argument("--url", default=os.environ.get("LIC_URL", "http://127.0.0.1:8080"))
    r.add_argument("--model", default="qwen3")
    r.add_argument("--rate", type=float, help="open-loop Poisson arrivals, req/s")
    r.add_argument("--concurrency", type=int, help="closed-loop users (or max active sessions)")
    r.add_argument("--num", type=int, help="stop after this many requests")
    r.add_argument("--duration", type=float, help="stop sending after this many seconds")
    r.add_argument("--sessions", type=int, help="override the workload's session count")
    r.add_argument("--think-time", type=float, default=0.5, help="mean pause between session turns, s")
    r.add_argument("--timeout", type=float, default=120)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--tag")
    r.add_argument("--out", default="results/run.jsonl")
    r.add_argument("--slo-ttft", type=float, default=1.0)
    r.add_argument("--slo-tpot", type=float, default=0.05)
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--burst", help="start_s,length_s,multiplier: raise --rate during that window")
    r.add_argument("--pin", help="send every request to this worker (router header x-lic-pin-worker)")
    r.add_argument("--rate-schedule", help="piecewise open-loop rate: 't0:rate,t1:rate,...' (seconds from start)")
    s = sub.add_parser("summary")
    s.add_argument("paths", nargs="+")
    s.add_argument("--tag")
    s.add_argument("--slo-ttft", type=float, default=1.0)
    s.add_argument("--slo-tpot", type=float, default=0.05)
    s.add_argument("--json", action="store_true")
    s.add_argument("--per-worker", action="store_true", help="TTFT/TPOT per worker (canary comparisons)")
    s.add_argument("--class", dest="klass", choices=["short", "long"], help="only short or long prompts")
    a = ap.parse_args()
    if a.cmd == "run":
        if not (a.num or a.duration or WORKLOADS[a.workload].sessions):
            ap.error("give --num or --duration")
        asyncio.run(run(a))
    else:
        if a.tag:
            summarize(a.paths, a.slo_ttft, a.slo_tpot, tag=a.tag, as_json=a.json, klass=a.klass,
                      per_worker=a.per_worker)
        else:
            tags = []
            for p in a.paths:
                for path in glob.glob(p):
                    for l in open(path):
                        t = json.loads(l)["tag"]
                        if t not in tags:
                            tags.append(t)
            for t in tags:
                summarize(a.paths, a.slo_ttft, a.slo_tpot, tag=t, as_json=a.json, klass=a.klass,
                          per_worker=a.per_worker)


if __name__ == "__main__":
    main()
