"""Render a self-contained Verilator suite timing report."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import re


TEMPLATE = Path(__file__).with_suffix(".html")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(record, field, *, integer=False, lower=0):
    n = record.get(field)
    _require(type(n) in ((int,) if integer else (int, float)) and isfinite(n)
             and (lower is None or n >= lower), f"invalid {field}")
    return n


def _validate(data):
    _require(isinstance(data, dict) and data.get("test") == "make test SIM=verilator",
             "expected a Verilator suite report")
    versions = data.get("versions")
    _require(isinstance(versions, dict) and versions and
             all(isinstance(v, str) and v for v in versions.values()), "invalid versions")
    runs = data.get("runs")
    _require(isinstance(runs, list) and len(runs) == 2, "expected two runs")
    counts = []
    for stage, run in zip(("cold", "warm"), runs):
        _require(isinstance(run, dict) and run.get("stage") == stage, f"expected {stage} run")
        _require(_number(run, "wall_s") > 0, "wall_s must be positive")
        _number(run, "cache_bytes", integer=True)
        calls = sum(_number(run, k, integer=True) for k in ("hits", "misses", "bypasses"))
        summary = run.get("summary")
        _require(isinstance(summary, str), "missing pytest summary")
        _require(not re.search(r"\b[1-9]\d* (failed|errors?)\b", summary), "failed suite")
        tests = {k: int(v) for v, k in re.findall(
            r"\b(\d+) (passed|skipped|deselected|xfailed|xpassed)\b", summary)}
        _require(tests.get("passed", 0) > 0 and calls > 0, "expected successful tests and simulations")
        counts.append((tests, calls))
    _require(counts[0] == counts[1], "cold and warm coverage differs")
    if "timings" not in data:
        return counts[0], None
    timings = data["timings"]
    _require(isinstance(timings, list), "invalid timings")
    coverage = {}
    for row in timings:
        _require(isinstance(row, dict) and isinstance(row.get("top"), str) and row["top"],
                 "expected simulation top")
        for name in ("module", "key", "bypass_reason"):
            value = row.get(name)
            _require(value is None or isinstance(value, str) and value, f"invalid {name}")
        key = tuple(row.get(k) for k in ("module", "top", "key", "bypass_reason"))
        _require(key not in coverage, "duplicate simulation timing")
        coverage[key] = _number(row, "calls", integer=True, lower=1)
        savings = _number(row, "cold_s") - _number(row, "warm_s")
        _require(isclose(_number(row, "saved_s", lower=None), savings, abs_tol=1e-9),
                 "inconsistent saved_s")
    _require(sum(coverage.values()) == counts[0][1], "timings disagree with simulation counts")
    return counts[0], coverage


def prepare(current, baseline=None):
    """Only compute a percentage when the available metadata matches."""
    counts, coverage = _validate(current)
    warnings = []
    delta = None
    if baseline is not None:
        older_counts, older_coverage = _validate(baseline)
        if counts != older_counts:
            warnings.append("Test or simulation counts differ.")
        if current["versions"] != baseline["versions"]:
            warnings.append("Tool versions differ.")
        if coverage is not None and older_coverage is not None and coverage != older_coverage:
            warnings.append("Simulation keys or coverage differ.")
        if not warnings:
            delta = 100 * (current["runs"][1]["wall_s"] / baseline["runs"][1]["wall_s"] - 1)
    return dict(current=current, baseline=baseline, warnings=warnings, warm_delta_pct=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path("build/sim-suite.json"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, default=Path("build/sim-report.html"))
    args = parser.parse_args()
    try:
        output = args.output
        _require(output.suffix.lower() in (".html", ".htm"), "expected HTML output")
        for path in (args.source, args.baseline, TEMPLATE, Path(__file__)):
            if path and (path.resolve() == output.resolve() or
                         output.exists() and output.samefile(path)):
                raise ValueError("output must be distinct from input and tool files")
        current = json.loads(args.source.read_bytes())
        baseline = json.loads(args.baseline.read_bytes()) if args.baseline else None
        _require(not args.baseline or baseline is not None, "invalid baseline")
        payload = json.dumps(prepare(current, baseline), allow_nan=False).translate(
            str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026"}))
        template = TEMPLATE.read_text(encoding="utf-8")
        _require(template.count("__REPORT_JSON__") == 1, "invalid report template")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(template.replace("__REPORT_JSON__", payload), encoding="utf-8")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
