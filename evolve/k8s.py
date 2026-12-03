"""Tiny Kubernetes access layer: in-cluster REST with the pod's service account, or kubectl
from the host. Only the verbs the reconciler needs. FakeCluster (tests) implements the same API."""
from __future__ import annotations

import json
import os
import subprocess

import httpx

SA = "/var/run/secrets/kubernetes.io/serviceaccount"
PATHS = {  # kind -> (api prefix, plural)
    "Deployment": ("/apis/apps/v1", "deployments"),
    "ConfigMap": ("/api/v1", "configmaps"),
    "Pod": ("/api/v1", "pods"),
    "Node": ("/api/v1", "nodes"),
}


def _path(kind: str, ns: str | None, name: str | None = None) -> str:
    pre, plural = PATHS[kind]
    p = f"{pre}/namespaces/{ns}/{plural}" if ns else f"{pre}/{plural}"
    return f"{p}/{name}" if name else p


class Kube:
    def __init__(self):
        self.incluster = os.path.exists(f"{SA}/token")
        if self.incluster:
            self.http = httpx.Client(base_url="https://kubernetes.default.svc", verify=f"{SA}/ca.crt", timeout=15,
                                     headers={"Authorization": f"Bearer {open(f'{SA}/token').read()}"})

    def _kubectl(self, *args, stdin: str | None = None) -> str:
        return subprocess.run(["kubectl", *args], input=stdin, capture_output=True, text=True, check=True).stdout

    def get(self, kind: str, ns: str | None = None, name: str | None = None, selector: str | None = None) -> dict:
        path = _path(kind, ns, name)
        if selector:
            path += f"?labelSelector={selector}"
        if self.incluster:
            r = self.http.get(path)
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            return r.json()
        try:
            return json.loads(self._kubectl("get", "--raw", path))
        except subprocess.CalledProcessError as e:
            if "NotFound" in e.stderr or "not found" in e.stderr:
                return {}
            raise

    def apply(self, obj: dict) -> dict:
        """Create or replace (server-side apply with a fixed field manager)."""
        kind, md = obj["kind"], obj["metadata"]
        if self.incluster:
            r = self.http.patch(_path(kind, md.get("namespace"), md["name"]) + "?fieldManager=lic-evolve&force=true",
                                content=json.dumps(obj), headers={"Content-Type": "application/apply-patch+yaml"})
            r.raise_for_status()
            return r.json()
        return json.loads(self._kubectl("apply", "--server-side", "--force-conflicts", "--field-manager=lic-evolve",
                                        "-o", "json", "-f", "-", stdin=json.dumps(obj)))

    def patch(self, kind: str, ns: str, name: str, patch: dict) -> dict:
        if self.incluster:
            r = self.http.patch(_path(kind, ns, name), content=json.dumps(patch),
                                headers={"Content-Type": "application/strategic-merge-patch+json"})
            r.raise_for_status()
            return r.json()
        return json.loads(self._kubectl("-n", ns, "patch", kind.lower(), name, "-o", "json", "-p", json.dumps(patch)))

    def delete(self, kind: str, ns: str, name: str) -> None:
        if self.incluster:
            r = self.http.delete(_path(kind, ns, name))
            if r.status_code not in (200, 202, 404):
                r.raise_for_status()
            return
        self._kubectl("-n", ns, "delete", kind.lower(), name, "--ignore-not-found")
