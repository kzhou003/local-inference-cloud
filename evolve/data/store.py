"""Read the experience store: JSON lines written by the router (router/telemetry.py)."""
from __future__ import annotations

import glob
import json
import os


def load(root: str, tags: list[str] | None = None, since: float | None = None, until: float | None = None) -> dict[str, list[dict]]:
    """Return {"decision": [...], "outcome": [...], "control": [...]} from root/experience/*.jsonl.
    Filters: run tags (x-lic-tag) and a wall-clock window on each row's ts."""
    out: dict[str, list[dict]] = {"decision": [], "outcome": [], "control": []}
    files = sorted(glob.glob(os.path.join(root, "experience", "*.jsonl"))) if os.path.isdir(os.path.join(root, "experience")) \
        else sorted(glob.glob(root))
    for path in files:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a torn last line from a killed writer
                t = r.get("type")
                if t not in out:
                    continue
                if tags and t != "control" and r.get("tag") not in tags:
                    continue
                ts = r.get("ts", 0)
                if (since and ts < since) or (until and ts > until):
                    continue
                out[t].append(r)
    return out
