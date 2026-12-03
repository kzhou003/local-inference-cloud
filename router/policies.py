"""Routing policies. Each policy picks one worker from the eligible candidates.

The ladder follows the playbook (section 6.1):
  rr -> least -> p2c -> session -> prefix -> cache_load

All policies see the same Worker objects, whose load fields the router keeps up to date:
  inflight         requests currently proxied to the worker
  inflight_tokens  estimated prompt + max_tokens of those requests (a token-weighted load)

`prefix` and `cache_load` use PrefixIndex, the router's *prediction* of which worker holds
which prompt prefix in its KV cache. It is only a prediction: the router records where it
sent a prefix, it does not see the engine's real block table or evictions (see S3).
"""
from __future__ import annotations

import hashlib
import itertools
import random
from collections import OrderedDict
from dataclasses import dataclass, field

BLOCK_CHARS = 256  # ~64 tokens of English text per prefix block (vLLM's KV block is 16 tokens)


@dataclass
class Worker:
    id: str            # pod name
    url: str           # http://10.42.x.y:8000
    pool: str
    ready: bool = True
    inflight: int = 0
    inflight_tokens: int = 0
    fail_until: float = 0.0
    served: int = 0
    # --- evolution lab (Stage 1/2/7 state, kept by the router) ---
    prefill_pending: int = 0      # est. uncached prompt tokens of requests that have no first byte yet
    decode_active: int = 0        # requests past their first byte (decoding)
    reserved_kv: int = 0          # KV tokens reserved by the quantile reservation gate
    fail_streak: int = 0          # consecutive failures (reactive circuit breaker)
    # engine view scraped from the worker's /metrics: running, waiting, kv_usage, ts (monotonic)
    engine: dict = field(default_factory=dict)


@dataclass
class RequestCtx:
    prompt_text: str
    prompt_tokens_est: int
    max_tokens: int
    session: str | None
    priority: str = "interactive"
    block_hashes: list[str] = field(default_factory=list)
    pin: str | None = None   # debug: x-lic-pin-worker forces one worker (used by S6/S9)
    # --- evolution lab: arrival-time features only (nothing that is known after completion) ---
    request_id: str = ""
    task: str = "chat"            # x-task-type header: the endpoint / product surface, known at arrival
    tag: str = ""                 # x-lic-tag: experiment run tag, copied into the experience log
    reserve_tokens: int = 0       # KV tokens the reservation gate holds for this request


def block_hashes(text: str, block_chars: int = BLOCK_CHARS) -> list[str]:
    """Chained hashes of full prefix blocks, like vLLM's block hashing: block i's hash covers
    blocks 0..i, so two prompts share hash i only if their first i+1 blocks are identical."""
    out, h = [], b""
    for i in range(0, len(text) - block_chars + 1, block_chars):
        h = hashlib.blake2b(h + text[i : i + block_chars].encode(), digest_size=8).digest()
        out.append(h.hex())
    return out


class PrefixIndex:
    """block hash -> workers that were sent this block recently (LRU, bounded)."""

    def __init__(self, capacity: int = 200_000):
        self.capacity = capacity
        self.map: OrderedDict[str, set[str]] = OrderedDict()

    def overlap_blocks(self, hashes: list[str], worker_id: str) -> int:
        n = 0
        for h in hashes:  # chained hashes: stop at the first miss
            ws = self.map.get(h)
            if not ws or worker_id not in ws:
                break
            n += 1
        return n

    def record(self, hashes: list[str], worker_id: str) -> None:
        for h in hashes:
            ws = self.map.pop(h, None) or set()
            ws.add(worker_id)
            self.map[h] = ws
        while len(self.map) > self.capacity:
            self.map.popitem(last=False)

    def forget_worker(self, worker_id: str) -> None:
        for ws in self.map.values():
            ws.discard(worker_id)


class Policy:
    name = "base"

    def pick(self, ctx: RequestCtx, cands: list[Worker]) -> tuple[Worker, dict]:
        raise NotImplementedError


class RoundRobin(Policy):
    name = "rr"

    def __init__(self):
        self.counter = itertools.count()

    def pick(self, ctx, cands):
        cands = sorted(cands, key=lambda w: w.id)
        return cands[next(self.counter) % len(cands)], {}


class LeastOutstanding(Policy):
    """Fewest in-flight requests. Counts requests, not work: a 6K-token prompt counts as 1."""
    name = "least"

    def pick(self, ctx, cands):
        low = min(w.inflight for w in cands)
        return random.choice([w for w in cands if w.inflight == low]), {}


class PowerOfTwo(Policy):
    """Sample two workers, take the one with less token-weighted load. O(1) instead of a full scan."""
    name = "p2c"

    def pick(self, ctx, cands):
        if len(cands) == 1:
            return cands[0], {}
        a, b = random.sample(cands, 2)
        return (a if a.inflight_tokens <= b.inflight_tokens else b), {}


def _rendezvous(key: str, cands: list[Worker]) -> Worker:
    # Highest-random-weight hashing: adding or removing a worker only moves the keys that
    # belonged to it (a plain hash % N would remap almost every session).
    return max(cands, key=lambda w: hashlib.blake2b(f"{key}|{w.id}".encode(), digest_size=8).digest())


class SessionAffinity(Policy):
    name = "session"

    def __init__(self):
        self.fallback = PowerOfTwo()

    def pick(self, ctx, cands):
        if not ctx.session:
            return self.fallback.pick(ctx, cands)
        return _rendezvous(ctx.session, cands), {}


class PrefixAware(Policy):
    """Cache-greedy: go wherever the longest predicted prefix lives; ties -> least token load.
    Maximises the predicted hit rate and ignores queueing, so a hot prefix makes a hot worker."""
    name = "prefix"

    def __init__(self, index: PrefixIndex):
        self.index = index

    def pick(self, ctx, cands):
        scored = [(self.index.overlap_blocks(ctx.block_hashes, w.id), -w.inflight_tokens, random.random(), w) for w in cands]
        best = max(scored, key=lambda t: t[:3])
        return best[3], {"overlap_blocks": best[0]}


class CacheLoad(Policy):
    """Dynamo-style cost: uncached prefill work + current load, lowest wins.

        cost(w) = prefill_weight * uncached_prompt_tokens(w) + inflight_tokens(w)

    A worker with a warm cache but a long queue can lose to an idle cold one, which is the
    point: minimise completion cost, not maximise hit rate (playbook 6.2)."""
    name = "cache_load"

    def __init__(self, index: PrefixIndex, prefill_weight: float = 1.0):
        self.index = index
        self.prefill_weight = prefill_weight

    def pick(self, ctx, cands):
        tok_per_block = max(1, ctx.prompt_tokens_est * BLOCK_CHARS // max(1, len(ctx.prompt_text)))
        best, best_cost, best_ov = None, None, 0
        for w in cands:
            ov = self.index.overlap_blocks(ctx.block_hashes, w.id)
            uncached = max(0, ctx.prompt_tokens_est - ov * tok_per_block)
            cost = self.prefill_weight * uncached + w.inflight_tokens + random.random()
            if best_cost is None or cost < best_cost:
                best, best_cost, best_ov = w, cost, ov
        return best, {"overlap_blocks": best_ov}


def make_policies(index: PrefixIndex) -> dict[str, Policy]:
    from costmodel import CostPolicy  # noqa: E402  (costmodel imports this module)
    from learned import LearnedPolicy
    cost = CostPolicy(index)
    ps = [RoundRobin(), LeastOutstanding(), PowerOfTwo(), SessionAffinity(), PrefixAware(index), CacheLoad(index),
          CostPolicy(index, name="workload", fixed_profile="WORKLOAD_AWARE"), cost, LearnedPolicy(cost)]
    out = {p.name: p for p in ps}
    cost.fallbacks = {"least": out["least"], "rr": out["rr"], "p2c": out["p2c"]}
    return out
