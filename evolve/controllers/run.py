"""Entry point of the lic-controller Deployment: python -m evolve.controllers.run"""
import os

import evolve  # noqa: F401
from evolve.controllers.adaptive import Runner
from evolve.prom import Prom

if __name__ == "__main__":
    state = os.environ.get("LIC_STATE_DIR", "/data")
    Runner(os.environ.get("LIC_ROUTER_URL", "http://lic-router.lic"), Prom(),
           os.path.join(state, "control", "adaptive.jsonl") if os.path.isdir(state) else None,
           interval=float(os.environ.get("LIC_CONTROLLER_INTERVAL", "5"))).run()
