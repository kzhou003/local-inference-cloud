"""Experience store writer (lab sections 06 and 08, step 1).

Two event types per request, written as JSON lines to /data/experience/<pod>-<UTC date>.jsonl:

  decision  written when the worker is chosen. Contains only what was known at decision time:
            request features, the per-candidate state snapshot, filter reasons, the action
            distribution, the chosen action and its propensity, policy version, shadow choice.
            feature_max_ts <= decision_ts is checked by the dataset gate.
  outcome   written when the response ends: status, TTFT, E2E, tokens, cut/cancel flags.

Keeping them separate (instead of one row written at the end) is the discipline that prevents
temporal leakage: an outcome field cannot be read by the decision path, because it does not
exist yet when the decision row is written. Rejected requests get a decision row with
action=null and an outcome row with the HTTP code, so the dataset keeps them (section 08:
"the training set must not contain only successful requests").

Writes go through an asyncio queue to a background task; the request path never blocks on disk.
If the directory is not writable the writer disables itself and the router keeps serving.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import socket
import time

SCHEMA_VERSION = "lic.experience/1"


def now_ts() -> float:
    return time.time()


class ExperienceWriter:
    def __init__(self, root: str | None):
        self.root = root
        self.q: asyncio.Queue | None = None
        self.enabled = bool(root)
        self.written = 0
        self.dropped = 0
        self.host = os.environ.get("HOSTNAME") or socket.gethostname()

    def start(self):
        if not self.enabled:
            return None
        try:
            os.makedirs(os.path.join(self.root, "experience"), exist_ok=True)
        except OSError as e:
            print(f"experience store disabled: {e!r}", flush=True)
            self.enabled = False
            return None
        self.q = asyncio.Queue(maxsize=50_000)
        return asyncio.create_task(self._run())

    def emit(self, rec: dict):
        if not self.enabled or self.q is None:
            return
        rec.setdefault("schema", SCHEMA_VERSION)
        rec.setdefault("ts", now_ts())
        try:
            self.q.put_nowait(rec)
        except asyncio.QueueFull:
            self.dropped += 1  # never block the fast path; the dataset gate reports join gaps

    def path(self) -> str:
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
        return os.path.join(self.root, "experience", f"{self.host}-{day}.jsonl")

    async def _run(self):
        while True:
            batch = [await self.q.get()]
            while not self.q.empty() and len(batch) < 2000:
                batch.append(self.q.get_nowait())
            try:
                with open(self.path(), "a") as f:
                    f.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in batch))
                self.written += len(batch)
            except OSError as e:
                self.dropped += len(batch)
                print(f"experience write failed: {e!r}", flush=True)
