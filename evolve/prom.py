"""Prometheus instant/range queries (in-cluster service, or through the gateway from the host)."""
from __future__ import annotations

import os

import httpx

DEFAULT = "http://prometheus.monitoring:9090/prometheus" if os.path.exists(
    "/var/run/secrets/kubernetes.io/serviceaccount/token") else "http://127.0.0.1:8080/prometheus"


class Prom:
    def __init__(self, base: str | None = None):
        self.base = (base or os.environ.get("LIC_PROM_URL") or DEFAULT).rstrip("/")
        self.http = httpx.Client(timeout=10)

    def query(self, q: str) -> list[tuple[dict, float]]:
        r = self.http.get(self.base + "/api/v1/query", params={"query": q})
        r.raise_for_status()
        return [(x["metric"], float(x["value"][1])) for x in r.json()["data"]["result"]]

    def scalar(self, q: str, default: float = 0.0) -> float:
        res = self.query(q)
        return res[0][1] if res else default

    def range(self, q: str, start: float, end: float, step: float = 5) -> list[tuple[dict, list[tuple[float, float]]]]:
        r = self.http.get(self.base + "/api/v1/query_range", params={"query": q, "start": start, "end": end, "step": step})
        r.raise_for_status()
        return [(x["metric"], [(float(t), float(v)) for t, v in x["values"]]) for x in r.json()["data"]["result"]]
