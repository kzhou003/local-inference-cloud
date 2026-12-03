import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "router"), os.path.join(ROOT, "loadgen")):
    if p not in sys.path:
        sys.path.insert(0, p)
