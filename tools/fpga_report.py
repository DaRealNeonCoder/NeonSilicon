"""Print the useful lines from a nextpnr --report JSON: fmax and utilization."""

import json
import sys


def main(path: str) -> None:
    with open(path) as f:
        report = json.load(f)

    for clock, info in report.get("fmax", {}).items():
        print(f"fmax  {clock}: {info['achieved']:.1f} MHz (target {info['constraint']:.1f} MHz)")

    used = {k: v for k, v in report.get("utilization", {}).items() if v.get("used")}
    for cell, info in sorted(used.items()):
        print(f"used  {cell:<14} {info['used']:>6} / {info['available']}")


if __name__ == "__main__":
    main(sys.argv[1])
