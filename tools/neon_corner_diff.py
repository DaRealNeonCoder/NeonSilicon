"""Compare LibreLane final metrics across corners and physical checks."""
import argparse
import json
import math
from pathlib import Path
import sys

TIMING = {"setup_ns": "timing__setup__ws", "hold_ns": "timing__hold__ws"}
CORNER = {
    **TIMING,
    "slew": "design__max_slew_violation__count",
    "cap": "design__max_cap_violation__count",
    "fanout": "design__max_fanout_violation__count",
}
PHYSICAL = {
    "route_drc": "route__drc_errors",
    "magic_drc": "magic__drc_error__count",
    "klayout_drc": "klayout__drc_error__count",
    "xor": "design__xor_difference__count",
    "lvs": "design__lvs_error__count",
    "antenna_nets": "antenna__violating__nets",
    "antenna_pins": "antenna__violating__pins",
    "route_antenna": "route__antenna_violation__count",
}


def corners(data):
    if not isinstance(data, dict):
        raise ValueError("expected a flat LibreLane metrics object")
    return {key.split("__corner:", 1)[1] for key in data
            if "__corner:" in key and key.split("__corner:", 1)[0] in CORNER.values()}


def read_value(data, key, slack):
    if key not in data:
        return None
    value = data[key]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid number for {key}")
    if not slack and (value < 0 or int(value) != value):
        raise ValueError(f"invalid count for {key}")
    return value


def compare(before, after, expected=None):
    names = corners(before) | corners(after)
    if not names or "" in names:
        raise ValueError("no valid timing corner set")
    if expected is not None and len(names) != expected:
        raise ValueError(f"expected {expected} corners, found {len(names)}")
    rows = []
    for corner in [*sorted(names), None]:
        fields = PHYSICAL if corner is None else CORNER
        for check, base in fields.items():
            key = base if corner is None else f"{base}__corner:{corner}"
            slack = check in TIMING
            old, new = (read_value(data, key, slack) for data in (before, after))
            delta = None if old is None or new is None else new - old
            if delta is None:
                change = "missing"
            elif delta == 0:
                change = "same"
            elif (delta < 0) == slack:
                change = "worse"
            else:
                change = "better"
            passed = None if new is None else (new >= 0 if slack else new == 0)
            rows.append(dict(corner=corner, check=check, before=old, after=new,
                             delta=delta, change=change, passed=passed))
    return dict(corners=len(names), missing=sum(r["change"] == "missing" for r in rows),
                regressions=sum(r["change"] == "worse" for r in rows),
                failures=sum(r["passed"] is False for r in rows), rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--expect-corners", type=int)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args(argv)
    try:
        data = [json.loads(p.read_text(encoding="utf-8-sig"))
                for p in (args.baseline, args.candidate)]
        report = compare(*data, args.expect_corners)
    except (OSError, ValueError, OverflowError) as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print("corner                 check             baseline    candidate   change  gate")
        for r in report["rows"]:
            if r["change"] == "same" and r["passed"]:
                continue
            gate = {True: "pass", False: "FAIL", None: "?"}[r["passed"]]
            print(f"{r['corner'] or 'physical':22} {r['check']:14} "
                  f"{str(r['before']):>12} {str(r['after']):>12} {r['change']:>8}  {gate}")
        print("  ".join(f"{k}={v}" for k, v in report.items() if k != "rows"))
    if report["missing"]:
        return 2
    return int(bool(report["failures"] or (args.fail_on_regression and report["regressions"])))


if __name__ == "__main__":
    sys.exit(main())
