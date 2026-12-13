"""Compare like-for-like SRAM projections. Exit 1 for regressions or 2 for invalid reports."""
import argparse
from fractions import Fraction
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


BENCH = "sram-projection-v1"
GRID = "SRAM analytical projections"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, field, *, integer=False, minimum=0):
    types = (int,) if integer else (int, float)
    _require(type(value) in types and isfinite(value) and value >= minimum,
             f"invalid {field}: {value!r}")
    return value


def _positive(row, key):
    value = _number(row.get(key), key)
    _require(value > 0, f"{key} must be positive")
    return value


def _integer(row, key):
    return _number(row.get(key), key, integer=True, minimum=1)


def _consistent(row, key, expected):
    _require(isclose(_positive(row, key), expected, rel_tol=1e-12), f"inconsistent {key}")


def _workload(row):
    return _integer(row, "context"), _positive(row, "ghz")


def _study(study, rows):
    length = len(rows)
    _require(isinstance(study, dict) and study.get("exhausted") is True
             and study.get("partial") is False, "partial or invalid study")
    failed = _number(study.get("failed"), "failed", integer=True)
    filtered = _number(study.get("filtered"), "filtered", integer=True)
    _require(failed == 0, "study has failed attempts")
    _require(_integer(study, "space_size") == _integer(study, "attempted") == length + filtered
             and _integer(study, "completed") == length, "inconsistent study coverage")
    history = study.get("history")
    _require(isinstance(history, list) and len(history) == length + filtered, "inconsistent study history")
    trials, numbers = {}, set()
    for trial in history:
        _require(isinstance(trial, dict) and trial.get("state") in ("PRUNED", "COMPLETE")
                 and trial.get("error") is None, "invalid trial state")
        number = _number(trial.get("number"), "trial number", integer=True)
        _require(number < len(history) and number not in numbers, "invalid or duplicate trial number")
        numbers.add(number)
        candidate = trial.get("candidate")
        _require(isinstance(candidate, list) and len(candidate) == 3
                 and all(type(v) is int and v > 0 for v in candidate), "invalid trial candidate")
        key = tuple(candidate)
        _require(key not in trials, "duplicate trial candidate")
        trials[key] = trial["state"]
    completed = {k for k, state in trials.items() if state == "COMPLETE"}
    designs = {(r["streams"], r["rtl"]["C"], r["rtl"]["ENGINES"]) for r in rows}
    _require(len(completed) == length and completed == designs, "study history disagrees with results")
    return sorted(trials)


def _grid(report):
    inputs = report.get("inputs")
    rows = report.get("results")
    _require(isinstance(inputs, dict) and isinstance(rows, list) and rows,
             "expected inputs and nonempty results")
    _workload(inputs)
    seeds = _integer(inputs, "seeds")
    first = _number(report.get("first_seed"), "first_seed", integer=True)
    _require(inputs.get("scenario") in ("low", "base", "high"), "invalid scenario")
    if inputs.get("streams") is not None:
        _integer(inputs, "streams")
    for key in ("minimum", "max_area", "max_sram", "max_usd", "max_watts",
                "other_watts", "pj_per_byte"):
        if inputs.get(key) is not None:
            _number(inputs[key], key)
    indexed = {}
    for row in rows:
        _require(isinstance(row, dict), "invalid result")
        count = _integer(row, "streams")
        _require(inputs.get("streams") in (None, count), "inconsistent streams")
        rtl = row.get("rtl")
        _require(isinstance(rtl, dict) and
                 {"C", "ENGINES", "WIDTH", "KV_PAGES", "ALL_SRAM"} <= rtl.keys(), "invalid rtl")
        for key in rtl:
            _integer(rtl, key)
        _require(rtl["ALL_SRAM"] == 1 and count % rtl["C"] == 0, "invalid SRAM configuration")
        if "tiles" in row:
            _require(_integer(row, "tiles") == 64 * rtl["C"], "inconsistent tiles")
        identity = (count, tuple(sorted(rtl.items())))
        _require(identity not in indexed, "duplicate Grid design")
        values = row.get("seed_tps")
        _require(isinstance(values, list) and len(values) == seeds, "inconsistent seed count")
        for value in values:
            _require(_number(value, "seed_tps") > 0, "nonpositive seed_tps")
        _consistent(row, "aggregate_tps", mean(values))
        cost = _positive(row, "usd")
        if "worst_stream_mean" in row:
            _consistent(row, "worst_stream_mean", min(values) / count)
        if "tps_per_usd" in row:
            _consistent(row, "tps_per_usd", row["aggregate_tps"] / cost)
        indexed[identity] = row
    timing = {key: report.get(key, {}) for key in ("unplaced_asap7_ps", "global_asap7", "routed_asap7")}
    workload = dict(inputs=inputs, first_seed=first, **timing)
    if "study" in report:
        workload["trial_space"] = _study(report["study"], rows)
    return GRID, workload, indexed


def _normalize(report):
    _require(isinstance(report, dict), "expected a report object")
    json.dumps(report, allow_nan=False)
    if report.get("kind") == GRID and "profile" not in report:
        return _grid(report)
    _require(report.get("profile") == BENCH and "kind" not in report and "study" not in report,
             "unsupported profile")
    rows = report.get("results")
    _require(isinstance(rows, dict) and rows, "expected nonempty benchmark results")
    profiles = {}
    for name, row in rows.items():
        _require(isinstance(name, str) and name and isinstance(row, dict), "invalid profile row")
        _require(row.get("memory") == "SRAM" and row.get("kv") in ("BF16", "INT8"),
                 f"{name}: invalid memory or kv")
        profiles[name] = (*_workload(row), _integer(row, "streams"), row["memory"], row["kv"])
    return BENCH, dict(profiles=profiles), rows


def _provenance(report):
    return dict(revision=report.get("revision"), dirty=report.get("dirty"), python=report.get("python"),
                sha256=report.get("sha256", report.get("study", {}).get("source_sha256")),
                source_sha256=report.get("source_sha256"))


def _rates(row, grid):
    rate = _positive(row, "aggregate_tps")
    _consistent(row, "per_stream_tps", rate / row["streams"])
    return dict(aggregate_tps=rate, per_stream_tps=row["per_stream_tps"],
                usd=row["usd"] if grid else None)


def _delta(old, new):
    # Decimal input boundaries matter. A change from 100 to 90 passes at 10%.
    return 100 * (Fraction(str(new)) / Fraction(str(old)) - 1)


def compare(baseline, current, max_drop_pct=0):
    """Match hardware identities independently of input rank and check every seed."""
    _require(_number(max_drop_pct, "max_drop_pct") <= 100, "max_drop_pct must be in [0, 100]")
    cutoff = -Fraction(str(max_drop_pct))
    profile, workload, old = _normalize(baseline)
    kind, new_workload, new = _normalize(current)
    _require(profile == kind, "different report profiles")
    _require(old.keys() == new.keys(), "different design coverage")
    _require(workload == new_workload, "different workloads, clocks, seeds or constraints")
    grid = profile == GRID
    results = []
    for key in sorted(old):
        before, after = old[key], new[key]
        a, b = _rates(before, grid), _rates(after, grid)
        delta = _delta(a["aggregate_tps"], b["aggregate_tps"])
        streams = before["streams"]
        context, ghz = _workload(workload["inputs"] if grid else before)
        name, rtl, usd_delta = key, None, None
        changes, regressed_seeds = [], []
        if grid:
            rtl = before["rtl"]
            name = f"{rtl['C']}C/{rtl['ENGINES']}E/{rtl['WIDTH']}W/{rtl['KV_PAGES']}P/{streams}S"
            usd_delta = b["usd"] - a["usd"]
            changes = [_delta(x, y) for x, y in zip(before["seed_tps"], after["seed_tps"], strict=True)]
            regressed_seeds = [workload["first_seed"] + i for i, d in enumerate(changes) if d < cutoff]
        results.append(dict(name=name, streams=streams, context=context, ghz=ghz, rtl=rtl,
                            baseline=a, current=b, delta_pct=float(delta), usd_delta=usd_delta,
                            seed_delta_pct=list(map(float, changes)), regressed_seeds=regressed_seeds,
                            regressed=delta < cutoff or bool(regressed_seeds)))
    regressions = sum(r["regressed"] for r in results)
    return dict(profile=profile, baseline=_provenance(baseline), current=_provenance(current),
                workload=workload, max_drop_pct=max_drop_pct, passed=not regressions,
                regressions=regressions, results=results)


def _unique(pairs):
    data = dict(pairs)
    _require(len(pairs) == len(data), "duplicate JSON key")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--max-drop-pct", type=float, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        reports = []
        for path in (args.baseline, args.current):
            if args.output and args.output.exists() and args.output.samefile(path):
                raise ValueError("output would overwrite an input")
            reports.append(json.loads(path.read_bytes(), object_pairs_hook=_unique))
        comparison = compare(*reports, max_drop_pct=args.max_drop_pct)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"{comparison['profile']} | maximum allowed drop {args.max_drop_pct:g}%")
    print("Design                     Ctx  GHz   N    Base t/s   Now t/s   Base/N    Now/N   Change   USD diff  Failed seeds")
    for r in comparison["results"]:
        a, b = r["baseline"], r["current"]
        seeds = ",".join(map(str, r["regressed_seeds"])) or "-"
        cost = "-" if r["usd_delta"] is None else f"{r['usd_delta']:+.2f}"
        print(f"{r['name']:25} {r['context']:5} {r['ghz']:4g} {r['streams']:3} "
              f"{a['aggregate_tps']:11.2f} {b['aggregate_tps']:9.2f} "
              f"{a['per_stream_tps']:8.2f} {b['per_stream_tps']:8.2f} "
              f"{r['delta_pct']:+7.3f}% {cost:>10}  {seeds}")
    print(f"{comparison['regressions']} of {len(comparison['results'])} designs regressed")
    return int(not comparison["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
