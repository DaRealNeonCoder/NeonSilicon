"""Summarize the functional coverage files written by the testbenches (build/cov/cov_*.json)."""
import glob
import json
import os
import sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "cov")
verbose = "-v" in sys.argv
for path in sorted(glob.glob(os.path.join(root, "cov_*.json"))):
    r = json.load(open(path))
    print(f"{r['name']}: {r['hit']}/{r['required']} bins hit, holes {r['holes'] or 'none'}, "
          f"{len(r['excluded'])} excluded")
    for k, v in r["excluded"].items():
        print(f"    excluded {k}: {v}")
    if verbose:
        for k, v in r["counts"].items():
            print(f"    {k}: {v}")
