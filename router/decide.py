"""The router's decision core, free of I/O: hard-constraint filter, reservation, and the choice of
(profile, worker) with its logged action distribution.

Both the live router (app.py) and the simulator (evolve/sim) call this module, so a policy that
was evaluated in simulation is byte-for-byte the policy that serves traffic.
"""
from __future__ import annotations

import random
import time

from costmodel import PROFILES
from learned import BanditModel, context_features, onehot, sample
from policies import PrefixIndex, RequestCtx, Worker, make_policies

COST_FAMILY = ("cost", "workload", "learned")


class Decider:
    def __init__(self, cfg: dict, index: PrefixIndex | None = None, rng: random.Random | None = None):
        self.cfg = cfg
        self.index = index or PrefixIndex()
        self.policies = make_policies(self.index)
        self.cost = self.policies["cost"]
        self.rng = rng or random.Random()
        self.prod_model = BanditModel(None)
        self.cand_model: BanditModel | None = None
        self.apply_derived()

    def apply_derived(self):
        c = self.cfg
        self.cost.profile = c.get("profile", "LOAD_BALANCED")
        self.cost.model.service.update(c.get("service_model") or {})
        res = c["reservation"]
        self.cost.model.osl_p50 = {t: q.get("p50", 0) for t, q in (res.get("table") or {}).items()}
        self.cost.model.kv_capacity = {p: int(v) for p, v in (res.get("capacity_tokens") or {}).items()} \
            if res.get("mode", "off") != "off" else {}
        lc = c["learned"]
        self.prod_model = BanditModel(lc.get("production"))
        self.policies["learned"].model = self.prod_model
        self.cand_model = BanditModel(lc["candidate"]) if lc.get("candidate") else None

    # ------------------------------------------------------------ hard constraints
    def reserve_for(self, ctx: RequestCtx) -> int:
        res = self.cfg["reservation"]
        mode = res.get("mode", "off")
        if mode == "off":
            return 0
        if mode == "ceiling":
            return ctx.prompt_tokens_est + ctx.max_tokens
        table = res.get("table") or {}
        q = table.get(ctx.task) or table.get("*") or {}
        osl = q.get(res.get("quantile", "p90"), ctx.max_tokens)
        return ctx.prompt_tokens_est + int(min(ctx.max_tokens, osl))

    def filter(self, workers, ctx: RequestCtx, pool: str, exclude: set[str], now: float | None = None):
        """Every filtered worker gets a reason (logged, checked by the dataset gate). A worker with
        no reservation always admits one request, so a request larger than the budget still runs."""
        now = time.monotonic() if now is None else now
        adm, res = self.cfg["admission"], self.cfg["reservation"]
        cap = adm.get("max_inflight_per_worker", 0)
        kv_cap = int((res.get("capacity_tokens") or {}).get(pool, 0) * (1 - res.get("margin", 0.0)))
        cands, out = [], []
        for w in workers:
            if w.pool != pool:
                continue
            why = None
            if ctx.pin and w.id != ctx.pin:
                why = "pin"
            elif w.id in exclude:
                why = "retry_exclude"
            elif w.fail_until > now:
                why = "breaker"
            elif cap > 0 and w.inflight >= cap:
                why = "inflight_cap"
            elif kv_cap and ctx.reserve_tokens and w.reserved_kv > 0 and w.reserved_kv + ctx.reserve_tokens > kv_cap:
                why = "kv_reservation"
            if why:
                out.append({"id": w.id, "reason": why})
            else:
                cands.append(w)
        return cands, out

    # ------------------------------------------------------------ choice
    def decide(self, ctx: RequestCtx, cands: list[Worker]) -> tuple[Worker, dict]:
        pname = self.cfg["policy"]
        if pname not in COST_FAMILY:
            w, info = self.policies[pname].pick(ctx, cands)
            return w, {**info, "arm": pname, "dist": {pname: 1.0}, "propensity": 1.0, "draw": "prod"}
        x = context_features(ctx, cands, self.index)
        if pname == "learned":
            prod = self.prod_model.dist(x)
        else:
            prod = onehot("WORKLOAD_AWARE" if pname == "workload" else self.cfg.get("profile", "LOAD_BALANCED"), list(PROFILES))
        lc = self.cfg["learned"]
        dist, draw = prod, "prod"
        cand_dist = self.cand_model.dist(x) if self.cand_model else None
        if cand_dist and lc.get("mode") == "canary":
            # the behaviour policy is the mixture; its probability is what OPE must divide by
            f = float(lc.get("canary_fraction", 0.0))
            keys = set(prod) | set(cand_dist)
            dist = {k: (1 - f) * prod.get(k, 0.0) + f * cand_dist.get(k, 0.0) for k in keys}
            draw = "canary" if self.rng.random() < f else "prod"
            arm = sample(cand_dist if draw == "canary" else prod, self.rng)
        else:
            arm = sample(prod, self.rng)
        if arm in PROFILES:
            w, info = self.cost.pick(ctx, cands, profile=arm)
        else:  # a non-cost baseline arm (e.g. "least")
            w, info = self.policies[arm].pick(ctx, cands)
        info.update({"arm": arm, "dist": {k: round(v, 4) for k, v in dist.items() if v > 0},
                     "propensity": round(dist.get(arm, 0.0), 6), "draw": draw, "x": {k: round(v, 4) for k, v in x.items()}})
        if cand_dist and lc.get("mode") in ("shadow", "canary"):
            info["shadow_arm"] = self.cand_model.greedy(x)
            info["shadow_version"] = self.cand_model.version
        return w, info

    def policy_version(self, cfg_rev: int) -> str:
        p = self.cfg["policy"]
        if p == "cost":
            return f"cost:{self.cfg.get('profile')}@r{cfg_rev}"
        if p == "learned":
            return f"learned:{self.prod_model.version}@r{cfg_rev}"
        return f"{p}@r{cfg_rev}"
