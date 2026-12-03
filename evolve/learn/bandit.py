"""Stage 6: train the profile bandit offline (direct method: one ridge regression per arm).

    reward_hat(x, a) = theta_a . x       theta_a = argmin sum_i w_i (r_i - theta_a . x_i)^2 + lam |theta_a|^2

Rows are weighted by 1 / propensity, clipped (w_max), so arms the logging policy rarely chose
still get a fair fit (a weighted regression is the "IPW-corrected direct method"). The output
is the artifact router/learned.py loads. Features come from the decision rows exactly as the
router computed them at decision time.
"""
from __future__ import annotations

import numpy as np

from learned import ARMS, FEATURES


def design(rows: list[dict], features=FEATURES) -> np.ndarray:
    return np.array([[r["x"].get(k, 0.0) for k in features] for r in rows], dtype=float)


def fit(rows: list[dict], arms=ARMS, features=FEATURES, lam: float = 1.0, w_max: float = 20.0,
        epsilon: float = 0.1, version: str = "b0001") -> dict:
    rows = [r for r in rows if r["reward"] is not None and r["arm"] in arms and r["x"]]
    weights, counts = {}, {}
    d = len(features)
    for a in arms:
        ra = [r for r in rows if r["arm"] == a]
        counts[a] = len(ra)
        if not ra:
            weights[a] = [0.0] * d
            continue
        X = design(ra, features)
        y = np.array([r["reward"] for r in ra])
        w = np.clip(1.0 / np.array([max(1e-6, r["propensity"] or 1.0) for r in ra]), 0, w_max)
        Xw = X * w[:, None]
        reg = lam * np.eye(d)
        reg[0, 0] = 1e-6  # do not shrink the bias
        theta = np.linalg.solve(X.T @ Xw + reg, Xw.T @ y)
        weights[a] = [round(float(v), 6) for v in theta]
    return {"name": "profile-bandit", "version": version, "arms": list(arms), "features": list(features),
            "weights": weights, "epsilon": epsilon, "trained_on": counts}


def predict(art: dict, x: dict[str, float]) -> dict[str, float]:
    v = np.array([x.get(k, 0.0) for k in art["features"]])
    return {a: float(np.dot(art["weights"][a], v)) for a in art["arms"]}


def greedy(art: dict, x: dict[str, float]) -> str:
    s = predict(art, x)
    return max(art["arms"], key=lambda a: (s[a], -art["arms"].index(a)))
