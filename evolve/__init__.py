"""lic-evolve: the control and learning planes of the local inference cloud.

The router (router/) is the fast path. This package is everything slower than one request:
discovery jobs, the adaptive controller, the experience-to-dataset factory, offline learning
and evaluation, the policy registry, the planner/validator/reconciler and a simulator.

The router's policy code is imported, not copied, so the simulator and the offline evaluator
run exactly the decision code that serves traffic.
"""
import os
import sys

ROUTER_DIR = os.environ.get("LIC_ROUTER_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "router")
if os.path.isdir(ROUTER_DIR) and ROUTER_DIR not in sys.path:
    sys.path.insert(0, ROUTER_DIR)
