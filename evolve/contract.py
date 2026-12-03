"""The Discovery Contract (lab section 06): every analyzer emits the same envelope.

    {"schema_version": "1.0", "observed_at": ..., "source": "hardware-discovery",
     "entity_id": "gpu-node-k3d-lic-agent-0", "revision": "sha256:...",
     "facts": {...},             what was read or measured, with no interpretation
     "derived_features": {...},  what we computed from the facts
     "confidence": {...},        per derived feature: measured | derived | assumed, and a score
     "valid_until": ..., "evidence": ["promql:...", "file:...", "k8s:..."]}

The planner reads only these documents, never raw logs. revision is a hash of facts +
derived_features, so re-running discovery on an unchanged cloud gives the same revision and
the planner can skip work (idempotence), while any real change produces a change event.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

SCHEMA_VERSION = "1.0"
REQUIRED = {"schema_version": str, "observed_at": str, "source": str, "entity_id": str, "revision": str,
            "facts": dict, "derived_features": dict, "confidence": dict, "valid_until": str, "evidence": list}


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def revision_of(facts: dict, derived: dict) -> str:
    blob = json.dumps({"facts": facts, "derived": derived}, sort_keys=True, default=str).encode()
    return "sha256:" + hashlib.sha256(blob).hexdigest()[:16]


def envelope(source: str, entity_id: str, facts: dict, derived: dict, confidence: dict, evidence: list[str],
             ttl_s: int = 600, now: dt.datetime | None = None, observations: dict | None = None) -> dict:
    """observations: volatile readings (memory in use, current PCIe gen) kept for the record but
    excluded from the revision hash, so an unchanged cloud keeps the same revision."""
    now = now or utcnow()
    return {"observations": observations or {},"schema_version": SCHEMA_VERSION, "observed_at": now.isoformat().replace("+00:00", "Z"),
            "source": source, "entity_id": entity_id, "revision": revision_of(facts, derived),
            "facts": facts, "derived_features": derived, "confidence": confidence,
            "valid_until": (now + dt.timedelta(seconds=ttl_s)).isoformat().replace("+00:00", "Z"),
            "evidence": evidence}


def validate(doc: dict) -> list[str]:
    errs = []
    for k, t in REQUIRED.items():
        if k not in doc:
            errs.append(f"missing {k}")
        elif not isinstance(doc[k], t):
            errs.append(f"{k} should be {t.__name__}")
    if errs:
        return errs
    if doc["schema_version"] != SCHEMA_VERSION:
        errs.append(f"schema_version {doc['schema_version']} != {SCHEMA_VERSION}")
    if doc["revision"] != revision_of(doc["facts"], doc["derived_features"]):
        errs.append("revision does not match facts + derived_features")
    for k in doc["derived_features"]:
        if k not in doc["confidence"]:
            errs.append(f"derived feature {k} has no confidence entry")
    if not doc["evidence"]:
        errs.append("no evidence")
    return errs


def is_fresh(doc: dict, now: dt.datetime | None = None) -> bool:
    now = now or utcnow()
    return dt.datetime.fromisoformat(doc["valid_until"].replace("Z", "+00:00")) > now
