"""Trace-driven simulator: N vLLM-like workers behind the real router decision code.

Why a simulator in a lab that has a real GPU: (1) CI can test policies without a GPU,
(2) off-policy estimates can be checked against ground truth (re-simulate the same trace with
the target policy), (3) weight sweeps and Pareto fronts take seconds instead of hours, and
(4) it models *separate* GPUs, which the time-sliced 5090 cannot.

Engine model (vLLM v1 scheduler, simplified):
  - one step = decode one token for every running sequence + up to `max_batched_tokens`
    of chunked prefill; step time = prefill_fixed + prefill_ms_per_token * prefill tokens
    + TPOT(batch size)                         (all measured on the 5090, see costmodel.py)
  - KV in blocks of 64 tokens; a sequence holds blocks for prompt + generated tokens
  - when a decode needs a block and none is free, the newest running sequence is preempted
    (recompute mode: freed, re-queued at the front, its prompt+generated tokens re-prefilled)
  - prefix cache: chained block hashes of finished prompts kept in free KV space, LRU-evicted
    on allocation; a hit skips prefill compute (memory is not de-duplicated across running seqs)

The router side uses router/decide.py (filter, reservation, decide) and router Worker objects,
so the policy under test is the production code. Engine gauges reach the router with a scrape
lag (`scrape_s`), like the live router's 1 s scrape.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from costmodel import DEFAULT_SERVICE, tpot_at
from decide import Decider
from policies import RequestCtx, Worker, block_hashes

BLOCK = 64
CHARS_PER_TOKEN = 4  # synthetic text is generated at exactly this ratio


@dataclass(eq=False)  # identity comparison: list.remove() must not compare prompt texts
class SimReq:
    rid: int
    arrival: float
    task: str
    isl: int
    osl: int
    ceiling: int
    text: str
    hashes: list = field(default_factory=list)
    ctx: RequestCtx | None = None
    worker: str | None = None
    decision: dict | None = None
    t_decide: float | None = None
    t_first: float | None = None
    t_end: float | None = None
    generated: int = 0
    prefill_left: int = 0
    blocks: int = 0
    preempted: int = 0
    status: str | None = None
    cached_tokens: int = 0
    uncached_est: int = 0


class SimWorker:
    def __init__(self, wid: str, kv_tokens: int = 23360, max_num_seqs: int = 64, max_batched_tokens: int = 8192,
                 service: dict | None = None):
        self.id = wid
        self.total_blocks = kv_tokens // BLOCK
        self.max_num_seqs = max_num_seqs
        self.max_batched = max_batched_tokens
        self.s = {**DEFAULT_SERVICE, **(service or {})}
        self.waiting: deque[SimReq] = deque()
        self.running: list[SimReq] = []
        self.used = 0
        self.cache: OrderedDict[str, None] = OrderedDict()
        self.busy = False
        self.preemptions = 0
        self.hits = 0
        self.queries = 0

    # -------------------------------------------------- KV bookkeeping
    def free_blocks(self) -> int:
        return self.total_blocks - self.used

    def _alloc(self, n: int) -> bool:
        if n > self.free_blocks():
            return False
        self.used += n
        while len(self.cache) > self.free_blocks():  # cached prefixes live in free space only
            self.cache.popitem(last=False)
        return True

    def _release(self, r: SimReq, keep_prefix: bool):
        self.used -= r.blocks
        r.blocks = 0
        if keep_prefix:
            for h in r.hashes:
                self.cache.pop(h, None)
                self.cache[h] = None
            while len(self.cache) > self.free_blocks():
                self.cache.popitem(last=False)

    def kv_usage(self) -> float:
        return self.used / self.total_blocks

    # -------------------------------------------------- one engine step
    def step(self, now: float) -> tuple[float, list[SimReq], list[SimReq]]:
        """Returns (duration, first-token requests, finished requests)."""
        decoding = [r for r in self.running if r.prefill_left == 0]
        # 1. decode: each decoding sequence may need one more block
        for r in list(decoding):
            if r not in decoding:
                continue  # preempted earlier in this step by another sequence's allocation
            ctx_len = r.isl + r.generated + 1
            need = math.ceil(ctx_len / BLOCK) - r.blocks
            while need > 0 and not self._alloc(need):
                victim = max(self.running, key=lambda x: x.t_decide or 0)  # newest first (vLLM recompute order)
                self.running.remove(victim)
                self._release(victim, keep_prefix=False)
                victim.prefill_left = victim.isl + victim.generated
                victim.preempted += 1
                self.preemptions += 1
                self.waiting.appendleft(victim)
                if victim in decoding:
                    decoding.remove(victim)
                if victim is r:
                    break
            if r in decoding:
                r.blocks += max(0, need)
        # 2. admit + chunked prefill
        budget = self.max_batched - len(decoding)
        while self.waiting and len(self.running) < self.max_num_seqs:
            r = self.waiting[0]
            ctx_len = r.isl + r.generated
            if r.generated == 0 and r.preempted == 0 and r.blocks == 0:
                self.queries += r.isl
                hit = 0
                for h in r.hashes:
                    if h in self.cache:
                        hit += 1
                        self.cache.move_to_end(h)
                    else:
                        break
                r.cached_tokens = min(r.isl - 1, hit * BLOCK)
                self.hits += r.cached_tokens
                r.prefill_left = r.isl - r.cached_tokens
            need = math.ceil(ctx_len / BLOCK)
            if not self._alloc(need):
                break
            r.blocks = need
            self.waiting.popleft()
            self.running.append(r)
        prefill_tok = 0
        firsts = []
        for r in self.running:
            if r.prefill_left > 0 and budget > 0:
                n = min(budget, r.prefill_left)
                r.prefill_left -= n
                budget -= n
                prefill_tok += n
                if r.prefill_left == 0 and r.t_first is None:
                    firsts.append(r)
        dur = 0.0
        if prefill_tok:
            dur += (self.s["prefill_ms_fixed"] + self.s["prefill_ms_per_token"] * prefill_tok) / 1000
        if decoding:
            dur += tpot_at(self.s["tpot_ms"], len(decoding)) / 1000
        done = []
        for r in decoding:
            r.generated += 1
            if r.generated >= r.osl:
                done.append(r)
        for r in done:
            self.running.remove(r)
            self._release(r, keep_prefix=True)
        # requests whose prefill just completed produce their first token at the end of this step
        for r in firsts:
            r.generated = max(r.generated, 1)
            if r.generated >= r.osl:
                self.running.remove(r)
                self._release(r, keep_prefix=True)
                done.append(r)
        return max(dur, 1e-4), firsts, done


def make_trace(workload, rate: float, duration: float, seed: int = 0, schedule: list[tuple[float, float]] | None = None) -> list[SimReq]:
    """Poisson arrivals with loadgen's task definitions (loadgen/loadgen.py WORKLOADS)."""
    rng = random.Random(seed)
    prefixes = [f"<sys{i}>" + "".join(rng.choice("abcdefghij ") for _ in range(workload.shared_prefix_tokens * CHARS_PER_TOKEN))
                for i in range(max(1, workload.n_prefixes))] if workload.shared_prefix_tokens else [""]
    tasks = workload.tasks or [("chat", 1.0, workload.input_tokens[0][0], workload.output_tokens[0][0], 0.0,
                                workload.output_tokens[0][0])]
    out, t, i = [], 0.0, 0
    while True:
        r_now = rate
        if schedule:
            r_now = [r for s, r in schedule if s <= t][-1] if any(s <= t for s, _ in schedule) else schedule[0][1]
        t += rng.expovariate(r_now)
        if t >= duration:
            break
        name, _, isl, med, sigma, ceiling = rng.choices(tasks, weights=[x[1] for x in tasks])[0]
        osl = max(1, min(ceiling, int(round(med * math.exp(sigma * rng.gauss(0, 1))))))
        pre = prefixes[rng.randrange(len(prefixes))]
        body = f"[{i}]" + "".join(rng.choice("klmnopqrst ") for _ in range(isl * CHARS_PER_TOKEN))
        text = pre + body
        n_tok = len(text) // CHARS_PER_TOKEN
        out.append(SimReq(i, t, name, n_tok, osl, ceiling, text, hashes=block_hashes(text)))
        i += 1
    return out


class Simulation:
    def __init__(self, cfg: dict, n_workers: int = 2, kv_tokens: int = 23360, max_num_seqs: int = 64,
                 service: dict | None = None, seed: int = 0, scrape_s: float = 1.0, log: list | None = None):
        random.seed(seed)  # policies break ties with the global RNG: seed it so a run is reproducible
        self.dec = Decider(cfg, rng=random.Random(seed))
        self.cfg = cfg
        self.sim_workers = {f"w{i}": SimWorker(f"w{i}", kv_tokens, max_num_seqs, service=service) for i in range(n_workers)}
        self.views = {wid: Worker(id=wid, url="", pool="interactive") for wid in self.sim_workers}
        self.scrape_s = scrape_s
        self.log = log
        self.now = 0.0
        self.queue: deque[SimReq] = deque()

    def _ctx(self, r: SimReq) -> RequestCtx:
        ctx = RequestCtx(prompt_text=r.text, prompt_tokens_est=max(1, int(len(r.text) / self.cfg.get("isl_chars_per_token", 4.0))),
                         max_tokens=r.ceiling, session=None, block_hashes=r.hashes, request_id=str(r.rid), task=r.task)
        ctx.reserve_tokens = self.dec.reserve_for(ctx)
        return ctx

    def _try_route(self, r: SimReq) -> bool:
        cands, filtered = self.dec.filter(self.views.values(), r.ctx, "interactive", set(), now=self.now)
        if not cands:
            return False
        w, info = self.dec.decide(r.ctx, cands)
        ov = info.get("overlap_blocks", self.dec.index.overlap_blocks(r.hashes, w.id))
        self.dec.index.record(r.hashes, w.id)
        r.worker, r.t_decide = w.id, self.now
        r.uncached_est = max(0, r.ctx.prompt_tokens_est - ov * 64)
        w.inflight += 1
        w.inflight_tokens += r.ctx.prompt_tokens_est + r.ctx.max_tokens
        w.prefill_pending += r.uncached_est
        w.reserved_kv += r.ctx.reserve_tokens
        if self.log is not None:
            r.decision = {"type": "decision", "request_id": str(r.rid), "attempt": 0, "tag": "sim", "decision_ts": self.now,
                          "feature_max_ts": self.views[w.id].engine.get("wall", 0.0), "policy": self.cfg["policy"],
                          "policy_version": self.dec.policy_version(0), "pool": "interactive",
                          "request": {"isl_est": r.ctx.prompt_tokens_est, "ceiling": r.ceiling, "task": r.task,
                                      "blocks": len(r.hashes), "reserve": r.ctx.reserve_tokens},
                          "candidates": [{"id": c.id, "overlap_blocks": self.dec.index.overlap_blocks(r.hashes, c.id)} for c in cands],
                          "filtered": filtered, "action": {"worker": w.id, "arm": info["arm"]}, "dist": info["dist"],
                          "propensity": info["propensity"], "draw": info["draw"], "x": info.get("x")}
            self.log.append(r.decision)
        sw = self.sim_workers[w.id]
        sw.waiting.append(r)
        return True

    def _release(self, r: SimReq):
        w = self.views[r.worker]
        w.inflight -= 1
        w.inflight_tokens -= r.ctx.prompt_tokens_est + r.ctx.max_tokens
        if r.t_first is None:
            w.prefill_pending -= r.uncached_est
        else:
            w.decode_active -= 1
        w.reserved_kv -= r.ctx.reserve_tokens

    def run(self, trace: list[SimReq], queue_timeout: float | None = None) -> list[SimReq]:
        qt = queue_timeout if queue_timeout is not None else self.cfg["admission"].get("queue_timeout_s", 30)
        max_q = self.cfg["admission"].get("max_queue", 0)
        ev: list = []
        seq = 0
        for r in trace:
            heapq.heappush(ev, (r.arrival, seq, "arrive", r))
            seq += 1
        t_end_trace = trace[-1].arrival if trace else 0.0
        t = 0.0
        while t <= t_end_trace + 600:
            heapq.heappush(ev, (t, seq, "scrape", None))
            seq += 1
            t += self.scrape_s
        while ev:
            self.now, _, kind, obj = heapq.heappop(ev)
            if kind == "scrape":
                for wid, sw in self.sim_workers.items():
                    self.views[wid].engine = {"running": len(sw.running), "waiting": len(sw.waiting),
                                              "kv_usage": round(sw.kv_usage(), 4), "wall": self.now}
                if not any(sw.busy or sw.waiting or sw.running for sw in self.sim_workers.values()) and not self.queue \
                        and not any(k == "arrive" for _, _, k, _ in ev):
                    break
                continue
            if kind == "arrive":
                r = obj
                r.ctx = self._ctx(r)
                if self.queue or not self._try_route(r):
                    if max_q and len(self.queue) >= max_q:
                        r.status = "429"
                        self._log_reject(r)
                        continue
                    self.queue.append(r)
                    heapq.heappush(ev, (self.now + qt, seq, "timeout", r))
                    seq += 1
            elif kind == "timeout":
                if obj in self.queue:
                    self.queue.remove(obj)
                    obj.status = "503"
                    self._log_reject(obj)
            elif kind == "step_done":
                sw, firsts, done = obj
                for r in firsts:
                    if r.t_first is None:
                        r.t_first = self.now
                        v = self.views[r.worker]
                        v.prefill_pending -= r.uncached_est
                        v.decode_active += 1
                for r in done:
                    r.t_end = self.now
                    r.status = "200"
                    self._release(r)
                    self._log_outcome(r)
                sw.busy = False
                while self.queue and self._try_route(self.queue[0]):
                    self.queue.popleft()
            for sw in self.sim_workers.values():
                if not sw.busy and (sw.waiting or sw.running):
                    dur, firsts, done = sw.step(self.now)
                    sw.busy = True
                    heapq.heappush(ev, (self.now + dur, seq, "step_done", (sw, firsts, done)))
                    seq += 1
        return trace

    def _log_reject(self, r: SimReq):
        if self.log is not None:
            self.log.append({"type": "decision", "request_id": str(r.rid), "attempt": 0, "tag": "sim", "decision_ts": self.now,
                             "feature_max_ts": 0.0, "policy": self.cfg["policy"], "pool": "interactive",
                             "request": {"isl_est": r.ctx.prompt_tokens_est, "ceiling": r.ceiling, "task": r.task},
                             "action": None, "reject_reason": "queue_full" if r.status == "429" else "queue_timeout"})
            self.log.append({"type": "outcome", "request_id": str(r.rid), "attempt": 0, "tag": "sim", "status": int(r.status)})

    def _log_outcome(self, r: SimReq):
        if self.log is not None:
            q = (r.t_decide or r.arrival) - r.arrival
            self.log.append({"type": "outcome", "request_id": str(r.rid), "attempt": 0, "tag": "sim", "status": "200",
                             "queue_s": round(q, 4), "ttft_s": round(r.t_first - r.t_decide, 4),
                             "tpot_s": round((r.t_end - r.t_first) / max(1, r.osl - 1), 5), "e2e_s": round(r.t_end - r.arrival, 4),
                             "completion_tokens": r.osl, "prompt_tokens": r.isl})


def summarize(trace: list[SimReq], sims: Simulation | None = None, slo_ttft: float = 1.0, slo_tpot: float = 0.05) -> dict:
    ok = [r for r in trace if r.status == "200"]
    span = max((r.t_end for r in ok), default=1.0) - min((r.arrival for r in trace), default=0.0)
    ttft = sorted(r.t_first - r.arrival for r in ok)
    tpot = sorted((r.t_end - r.t_first) / max(1, r.osl - 1) for r in ok)
    good = [r for r in ok if r.t_first - r.arrival <= slo_ttft and (r.t_end - r.t_first) / max(1, r.osl - 1) <= slo_tpot]

    def p(xs, q):
        return round(xs[int(q * (len(xs) - 1))], 4) if xs else None
    out = {"requests": len(trace), "ok": len(ok), "rejected": sum(1 for r in trace if r.status in ("429", "503")),
           "goodput_rps": round(len(good) / span, 2), "slo_attainment": round(len(good) / max(1, len(trace)), 3),
           "ttft_p50": p(ttft, .5), "ttft_p99": p(ttft, .99), "tpot_p50": p(tpot, .5), "tpot_p99": p(tpot, .99),
           "out_tok_s": round(sum(r.osl for r in ok) / span, 1), "preempted_reqs": sum(1 for r in trace if r.preempted)}
    if sims:
        q = sum(w.queries for w in sims.sim_workers.values())
        out["preemptions"] = sum(w.preemptions for w in sims.sim_workers.values())
        out["prefix_hit_rate"] = round(sum(w.hits for w in sims.sim_workers.values()) / q, 3) if q else 0.0
    return out
