"""Stage 6: a contextual bandit that picks a cost-model *profile* per request.

The action space is deliberately small and safe: the bandit chooses among validated profiles
(LOAD_BALANCED, KV_LOCALITY, SLO_PRIORITY), and the cost model then chooses the worker among
candidates that already passed the hard constraints. A learned policy therefore cannot route to
an unhealthy or over-reserved worker: the safety gate runs first (lab section 04).

The artifact is a linear reward model per arm, trained offline (evolve.learn.bandit):

    {"name": "profile-bandit", "version": "b0003", "arms": [...], "features": [...],
     "weights": {"LOAD_BALANCED": [...], ...}, "epsilon": 0.1}

Every decision logs the full action distribution and the propensity of the chosen arm, which is
what off-policy evaluation needs. A deterministic policy has propensity 1 for its arm and 0 for
the rest, and no OPE estimator can evaluate a different policy on such logs.
"""
from __future__ import annotations

import math
import random

from policies import Policy, PrefixIndex, RequestCtx, Worker

# Arms: three cost-model profiles plus plain least-outstanding. Including a simple baseline as an
# arm lets the learner fall back to it in regimes where the cost model's assumptions are wrong
# (E3: on a time-sliced GPU, the interference term segregates work and loses to round robin).
ARMS = ["LOAD_BALANCED", "KV_LOCALITY", "SLO_PRIORITY", "least"]
TASKS = ["chat", "summarize", "code", "extract"]
FEATURES = (["bias", "isl_k", "ceiling_k"] + [f"task_{t}" for t in TASKS]
            + ["load_mean", "load_spread", "kv_mean", "waiting", "best_overlap", "overlap_gap"])


def context_features(ctx: RequestCtx, cands: list[Worker], index: PrefixIndex) -> dict[str, float]:
    """Arrival-time features only. Nothing here may depend on the request's outcome: the real
    output length, the TTFT, or the lab's x-lic-sim-output-tokens header (tests enforce this)."""
    n = max(1, len(cands))
    loads = [w.inflight for w in cands] or [0]
    ovs = [index.overlap_blocks(ctx.block_hashes, w.id) for w in cands] or [0]
    nb = max(1, len(ctx.block_hashes))
    least = min(range(len(loads)), key=lambda i: loads[i]) if cands else 0
    f = {
        "bias": 1.0,
        "isl_k": ctx.prompt_tokens_est / 1000,
        "ceiling_k": ctx.max_tokens / 1000,
        "load_mean": sum(loads) / n / 16,
        "load_spread": (max(loads) - min(loads)) / 16,
        "kv_mean": sum(float(w.engine.get("kv_usage", 0.0)) for w in cands) / n,
        "waiting": sum(int(w.engine.get("waiting", 0)) for w in cands) / 8,
        "best_overlap": max(ovs) / nb,
        "overlap_gap": (max(ovs) - ovs[least]) / nb,
    }
    for t in TASKS:
        f[f"task_{t}"] = 1.0 if ctx.task == t else 0.0
    return f


def onehot(arm: str, arms: list[str]) -> dict[str, float]:
    return {a: (1.0 if a == arm else 0.0) for a in arms}


def mix(p: dict[str, float], q: dict[str, float], frac_q: float) -> dict[str, float]:
    keys = set(p) | set(q)
    return {k: (1 - frac_q) * p.get(k, 0.0) + frac_q * q.get(k, 0.0) for k in keys}


def sample(dist: dict[str, float], rng: random.Random = random) -> str:
    u, acc = rng.random(), 0.0
    items = sorted(dist.items())
    for k, p in items:
        acc += p
        if u < acc:
            return k
    return items[-1][0]


class BanditModel:
    def __init__(self, artifact: dict | None = None):
        self.artifact = artifact or {}
        self.arms = self.artifact.get("arms", ARMS)
        self.features = self.artifact.get("features", FEATURES)
        self.weights = self.artifact.get("weights")
        self.epsilon = float(self.artifact.get("epsilon", 1.0 if not self.weights else 0.1))
        self.version = self.artifact.get("version", "uniform")

    def scores(self, x: dict[str, float]) -> dict[str, float]:
        if not self.weights:
            return {a: 0.0 for a in self.arms}
        v = [x.get(k, 0.0) for k in self.features]
        return {a: sum(wi * xi for wi, xi in zip(self.weights[a], v)) for a in self.arms}

    def greedy(self, x: dict[str, float]) -> str:
        s = self.scores(x)
        return max(self.arms, key=lambda a: (s[a], -self.arms.index(a)))

    def dist(self, x: dict[str, float]) -> dict[str, float]:
        """epsilon-greedy: (1 - eps) on the greedy arm, eps spread uniformly over all arms."""
        k = len(self.arms)
        if not self.weights:
            return {a: 1.0 / k for a in self.arms}
        g = self.greedy(x)
        return {a: self.epsilon / k + (1 - self.epsilon) * (a == g) for a in self.arms}


class LearnedPolicy(Policy):
    """Policy 'learned': sample a profile from the bandit, let the cost model pick the worker."""
    name = "learned"

    def __init__(self, cost_policy, artifact: dict | None = None):
        self.cost = cost_policy
        self.model = BanditModel(artifact)

    def load(self, artifact: dict | None):
        self.model = BanditModel(artifact)

    def pick(self, ctx: RequestCtx, cands: list[Worker], arm: str | None = None):
        if arm is None:
            arm = sample(self.model.dist(context_features(ctx, cands, self.cost.index)))
        if arm in self.cost.PROFILE_NAMES:
            return self.cost.pick(ctx, cands, profile=arm)
        return self.cost.fallbacks[arm].pick(ctx, cands)


def entropy(dist: dict[str, float]) -> float:
    return -sum(p * math.log(p) for p in dist.values() if p > 0)
