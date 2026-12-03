"""Policy / plan registry with a release state machine and an append-only ledger (lab 07).

    DISCOVERED -> ANALYZED -> PLAN_GENERATED -> VALIDATED -> SHADOW -> CANARY -> PROMOTED
                                     \\             \\           \\        \\
                                      +-------------+-----------+--------+--> REJECTED / ROLLED_BACK

Every transition is a ledger line with the input artifact revisions, planner/policy version,
the evidence (gate results, benchmark numbers) and the actor. The ledger is the audit trail an
interviewer asks for: "why is policy b0007 in production, and what did it beat?"

Layout under root (the /data PVC in the cluster, ./state on a laptop):
    registry/<kind>/<version>/artifact.json   the thing itself (bandit weights, OSL table, plan)
    registry/<kind>/<version>/status.json     current state + history
    registry/ledger.jsonl                     append-only, all kinds
"""
from __future__ import annotations

import json
import os
import time

STATES = ["DISCOVERED", "ANALYZED", "PLAN_GENERATED", "VALIDATED", "SHADOW", "CANARY", "PROMOTED", "REJECTED",
          "ROLLED_BACK", "SUPERSEDED"]
NEXT = {
    None: {"DISCOVERED", "ANALYZED", "PLAN_GENERATED"},
    "DISCOVERED": {"ANALYZED", "REJECTED"},
    "ANALYZED": {"PLAN_GENERATED", "REJECTED"},
    "PLAN_GENERATED": {"VALIDATED", "REJECTED"},
    "VALIDATED": {"SHADOW", "CANARY", "PROMOTED", "REJECTED"},
    "SHADOW": {"CANARY", "REJECTED", "ROLLED_BACK"},
    "CANARY": {"PROMOTED", "ROLLED_BACK"},
    "PROMOTED": {"SUPERSEDED", "ROLLED_BACK"},
    "REJECTED": set(), "ROLLED_BACK": set(), "SUPERSEDED": set(),
}


class IllegalTransition(Exception):
    pass


class Registry:
    def __init__(self, root: str):
        self.root = os.path.join(root, "registry")
        os.makedirs(self.root, exist_ok=True)
        self.ledger = os.path.join(self.root, "ledger.jsonl")

    def _dir(self, kind: str, version: str) -> str:
        return os.path.join(self.root, kind, version)

    def next_version(self, kind: str, prefix: str) -> str:
        d = os.path.join(self.root, kind)
        n = len([x for x in os.listdir(d) if x.startswith(prefix)]) if os.path.isdir(d) else 0
        return f"{prefix}{n + 1:04d}"

    def put(self, kind: str, version: str, artifact: dict, state: str, actor: str, evidence: dict | None = None,
            inputs: dict | None = None) -> None:
        d = self._dir(kind, version)
        if os.path.exists(os.path.join(d, "status.json")):
            raise IllegalTransition(f"{kind}/{version} already exists")
        os.makedirs(d, exist_ok=True)
        json.dump(artifact, open(os.path.join(d, "artifact.json"), "w"), indent=1, sort_keys=True)
        self._write_status(kind, version, {"state": None, "history": [], "inputs": inputs or {}})
        self.transition(kind, version, state, actor, evidence)

    def artifact(self, kind: str, version: str) -> dict:
        return json.load(open(os.path.join(self._dir(kind, version), "artifact.json")))

    def status(self, kind: str, version: str) -> dict:
        return json.load(open(os.path.join(self._dir(kind, version), "status.json")))

    def _write_status(self, kind, version, st):
        p = os.path.join(self._dir(kind, version), "status.json")
        tmp = p + ".tmp"
        json.dump(st, open(tmp, "w"), indent=1)
        os.replace(tmp, p)

    def transition(self, kind: str, version: str, to: str, actor: str, evidence: dict | None = None) -> dict:
        st = self.status(kind, version)
        frm = st["state"]
        if to not in NEXT[frm]:
            raise IllegalTransition(f"{kind}/{version}: {frm} -> {to} is not allowed")
        ev = {"ts": time.time(), "kind": kind, "version": version, "from": frm, "to": to, "actor": actor,
              "inputs": st.get("inputs", {}), "evidence": evidence or {}}
        st["state"] = to
        st["history"].append({k: ev[k] for k in ("ts", "from", "to", "actor")})
        self._write_status(kind, version, st)
        with open(self.ledger, "a") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        if to == "PROMOTED":  # exactly one promoted version per kind
            for v in self.versions(kind):
                if v != version and self.status(kind, v)["state"] == "PROMOTED":
                    self.transition(kind, v, "SUPERSEDED", actor, {"by": version})
        return ev

    def versions(self, kind: str) -> list[str]:
        d = os.path.join(self.root, kind)
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def current(self, kind: str, state: str = "PROMOTED") -> str | None:
        vs = [v for v in self.versions(kind) if self.status(kind, v)["state"] == state]
        return vs[-1] if vs else None

    def history(self, kind: str | None = None) -> list[dict]:
        if not os.path.exists(self.ledger):
            return []
        out = [json.loads(l) for l in open(self.ledger) if l.strip()]
        return [e for e in out if kind is None or e["kind"] == kind]
