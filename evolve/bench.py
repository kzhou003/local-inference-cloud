"""Benchmark client used by release gates: N task-typed requests at fixed concurrency, optionally
pinned to one worker (x-lic-pin-worker), so a canary and a stable pod can be measured side by
side under the same offered load. Uses loadgen's workload definitions."""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import sys
import time

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "loadgen"))
from loadgen import WORDS, WORKLOADS  # noqa: E402


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


async def one(http, url, wl, i, rng, tag, pin):
    name, _, isl, med, sigma, ceiling = rng.choices(wl.tasks, weights=[t[1] for t in wl.tasks])[0]
    osl = max(1, min(ceiling, int(round(med * math.exp(sigma * rng.gauss(0, 1))))))
    body = {"model": "qwen3", "messages": [{"role": "user", "content": f"[{tag}{i}] " + " ".join(rng.choice(WORDS) for _ in range(isl))}],
            "max_tokens": ceiling, "stream": True, "temperature": 0.0, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    h = {"x-task-type": name, "x-lic-sim-output-tokens": str(osl), "x-lic-tag": tag, "x-request-id": f"{tag}-{i}"}
    if pin:
        h["x-lic-pin-worker"] = pin
    t0 = time.monotonic()
    rec = {"task": name, "osl": osl, "status": None}
    t_first = t_last = None
    n = 0
    try:
        async with http.stream("POST", url + "/v1/chat/completions", json=body, headers=h) as r:
            rec["status"] = r.status_code
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    rec["completion_tokens"] = d["usage"].get("completion_tokens")
                if any((c.get("delta") or {}).get("content") for c in d.get("choices") or []):
                    now = time.monotonic()
                    t_first = t_first or now
                    t_last = now
                    n += 1
    except httpx.HTTPError as e:
        rec["status"] = repr(e)[:80]
    # token count comes from the usage block, never from counting chunks: detokenization can
    # merge tokens into one chunk or emit empty ones (the first gate version counted chunks and
    # rejected a healthy canary, see E9)
    rec["tokens"] = rec.get("completion_tokens") or 0
    if t_first:
        rec["ttft"] = t_first - t0
        rec["tpot"] = (t_last - t_first) / max(1, rec["tokens"] - 1)
    return rec


async def run(url: str, n: int, concurrency: int, tag: str, pin: str | None = None, workload: str = "MIX", seed: int = 0):
    wl = WORKLOADS[workload]
    rng = random.Random(seed)
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5)) as http:
        async def gated(i):
            async with sem:
                return await one(http, url.rstrip("/"), wl, i, rng, tag, pin)
        recs = await asyncio.gather(*(gated(i) for i in range(n)))
    return summarize(recs)


def summarize(recs: list[dict]) -> dict:
    ok = [r for r in recs if r["status"] == 200 and "ttft" in r and r["tokens"] == r["osl"]]
    return {"n": len(recs), "ok": len(ok), "errors": len(recs) - len(ok),
            "ttft_p50": pct([r["ttft"] for r in ok], .5), "ttft_p95": pct([r["ttft"] for r in ok], .95),
            "tpot_p50": pct([r["tpot"] for r in ok], .5), "tpot_p95": pct([r["tpot"] for r in ok], .95)}


def side_by_side(url, n, concurrency, tag, pins: dict[str, str], seed=0) -> dict:
    async def both():
        res = await asyncio.gather(*(run(url, n, concurrency, f"{tag}-{k}", pin=v, seed=seed) for k, v in pins.items()))
        return dict(zip(pins, res))
    return asyncio.run(both())


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "bench")), indent=1))
