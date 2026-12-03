"""Adaptive controller (lab 04, seconds-to-minutes loop).

Reads cluster signals every few seconds, classifies the traffic regime, and switches the router
between *validated* settings. It never invents weights: actions are a fixed table of profiles
and admission presets (bounded adaptation). Three mechanisms keep it from oscillating:

  hysteresis   separate enter / exit thresholds per regime (enter overload at 16 waiting, leave below 4)
  dwell        a regime must hold for `dwell_s` before the controller acts on it
  cooldown     at most one change per `cooldown_s`, and at most `max_changes` per 10 minutes

Priority (lab 04): hard constraints and the router's reactive breaker act per request and are
not touched here. This controller manages admission presets always, and the cost profile only
when the router's policy is "cost". When the policy is "learned", the bandit owns the profile.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

QUERIES = {
    "arrival_rps": 'sum(rate(lic_router_arm_total[20s]))',
    "queued": 'sum(lic_router_queue_depth) + sum(vllm:num_requests_waiting{pool="interactive"})',
    "kv_usage": 'avg(vllm:kv_cache_usage_perc{pool="interactive"})',
    "prefix_hit": 'sum(rate(vllm:prefix_cache_hits_total{pool="interactive"}[30s])) / clamp_min(sum(rate(vllm:prefix_cache_queries_total{pool="interactive"}[30s])), 1)',
    "preempt_rps": 'sum(rate(vllm:num_preemptions_total{pool="interactive"}[20s]))',
}

ACTIONS = {
    # regime -> (profile, admission preset)
    "OVERLOAD": ("SLO_PRIORITY", "protect"),
    "CACHE_HOT": ("KV_LOCALITY", "normal"),
    "NORMAL": ("LOAD_BALANCED", "normal"),
}
ADMISSION = {
    "normal": {"max_inflight_per_worker": 0, "max_queue": 0, "queue_timeout_s": 30},
    "protect": {"max_inflight_per_worker": 32, "max_queue": 64, "queue_timeout_s": 2.0},
}


@dataclass
class Thresholds:
    overload_enter_queued: float = 16
    overload_exit_queued: float = 4
    overload_enter_preempt: float = 2.0
    overload_exit_preempt: float = 0.2
    hot_enter: float = 0.6
    hot_exit: float = 0.4
    dwell_s: float = 10
    cooldown_s: float = 20
    max_changes: int = 6          # per 600 s


@dataclass
class AdaptiveController:
    th: Thresholds = field(default_factory=Thresholds)
    regime: str = "NORMAL"
    candidate: str = "NORMAL"
    candidate_since: float = 0.0
    last_change: float = -1e9
    changes: list = field(default_factory=list)
    applied: tuple | None = None

    def classify(self, s: dict[str, float]) -> str:
        """Hysteresis: the thresholds depend on the current regime."""
        th = self.th
        if self.regime == "OVERLOAD":
            if s["queued"] > th.overload_exit_queued or s["preempt_rps"] > th.overload_exit_preempt:
                return "OVERLOAD"
        elif s["queued"] > th.overload_enter_queued or s["preempt_rps"] > th.overload_enter_preempt:
            return "OVERLOAD"
        hot = s["prefix_hit"] > (th.hot_exit if self.regime == "CACHE_HOT" else th.hot_enter)
        return "CACHE_HOT" if hot and s["arrival_rps"] > 0.5 else "NORMAL"

    def step(self, s: dict[str, float], now: float, manage_profile: bool = True) -> dict | None:
        """Returns the router config change to make now, or None."""
        want = self.classify(s)
        if want != self.candidate:
            self.candidate, self.candidate_since = want, now
        # OVERLOAD is the protective direction: no dwell to enter it (dwell to leave it)
        dwell = 0 if (want == "OVERLOAD" and self.regime != "OVERLOAD") else self.th.dwell_s
        if want == self.regime or now - self.candidate_since < dwell:
            return None
        self.changes = [t for t in self.changes if now - t < 600]
        protective = want == "OVERLOAD"
        if not protective and (now - self.last_change < self.th.cooldown_s or len(self.changes) >= self.th.max_changes):
            return None
        prev = self.regime
        self.regime = want
        self.last_change = now
        self.changes.append(now)
        profile, adm = ACTIONS[want]
        change = {"admission": ADMISSION[adm]}
        if manage_profile:
            change["profile"] = profile
        return {"from": prev, "to": want, "change": change, "signals": {k: round(v, 3) for k, v in s.items()}}


class Runner:
    def __init__(self, router_url: str, prom, log_path: str | None, interval: float = 5.0):
        self.router_url = router_url.rstrip("/")
        self.prom = prom
        self.ctl = AdaptiveController()
        self.log_path = log_path
        self.interval = interval
        self.paused = os.environ.get("LIC_CONTROLLER_PAUSED", "0") == "1"
        self.last: dict = {}

    def signals(self) -> dict[str, float]:
        return {k: self.prom.scalar(q, 0.0) for k, q in QUERIES.items()}

    def log(self, rec: dict):
        rec = {"ts": time.time(), "controller": "adaptive", **rec}
        print(json.dumps(rec), flush=True)
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def tick(self):
        s = self.signals()
        st = httpx.get(self.router_url + "/admin/state", timeout=5).json()
        self.last = {"signals": s, "regime": self.ctl.regime, "paused": self.paused, "router_policy": st["policy"]}
        if self.paused:
            return
        act = self.ctl.step(s, time.monotonic(), manage_profile=st["policy"] == "cost")
        if act:
            httpx.post(self.router_url + "/admin/config", json=act["change"], headers={"x-lic-actor": "adaptive-controller"},
                       timeout=5).raise_for_status()
            self.log({"event": "regime_change", **act})

    def serve(self, port: int = 9100):
        runner = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.endswith("/metrics"):
                    lines = [f'lic_controller_regime{{regime="{r}"}} {int(r == runner.ctl.regime)}' for r in ACTIONS]
                    lines.append(f"lic_controller_paused {int(runner.paused)}")
                    lines += [f'lic_controller_signal{{name="{k}"}} {v}' for k, v in runner.last.get("signals", {}).items()]
                    body, ctype = ("\n".join(lines) + "\n").encode(), "text/plain"
                else:
                    body, ctype = json.dumps(runner.last).encode(), "application/json"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path.endswith(("/pause", "/resume")):
                    runner.paused = self.path.endswith("/pause")
                    runner.log({"event": "paused" if runner.paused else "resumed"})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"paused": runner.paused}).encode())

            def log_message(self, *a):
                pass

        threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever, daemon=True).start()

    def run(self):
        self.serve()
        while True:
            try:
                self.tick()
            except Exception as e:  # a controller bug must never take the data plane down
                print(f"controller tick failed: {e!r}", flush=True)
            time.sleep(self.interval)
