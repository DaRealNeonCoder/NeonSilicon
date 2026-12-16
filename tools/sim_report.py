"""Render a self-contained Verilator suite timing and RTL coverage report."""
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


def _validate_metric(metric, label):
    _require(isinstance(metric, dict), f"invalid {label} metric")
    hit = _number(metric, "hit", integer=True)
    total = _number(metric, "total", integer=True)
    _require(hit <= total, f"{label} hit exceeds total")
    pct = metric.get("pct")
    if pct is not None:
        _require(type(pct) in (int, float) and isfinite(pct) and 0 <= pct <= 100,
                 f"invalid {label} pct")


def _validate_coverage(cov):
    _require(isinstance(cov, dict), "invalid coverage summary")
    _require(cov.get("measurement_kind") == "rtl_coverage",
             "expected coverage summary with measurement_kind='rtl_coverage'")
    totals = cov.get("totals")
    _require(isinstance(totals, dict), "invalid coverage totals")
    for kind in ("line", "branch", "toggle", "user"):
        _validate_metric(totals.get(kind), f"totals.{kind}")
    modules = cov.get("modules")
    _require(isinstance(modules, list), "invalid coverage modules")
    for mod in modules:
        _require(isinstance(mod, dict) and isinstance(mod.get("module"), str) and mod["module"],
                 "invalid coverage module entry")
        _require(isinstance(mod.get("file"), str) and mod["file"], "invalid coverage file")
        for kind in ("line", "branch", "toggle", "user"):
            _validate_metric(mod.get(kind), f"{mod['module']}.{kind}")
    holes = cov.get("holes")
    _require(isinstance(holes, dict), "invalid coverage holes")


def prepare(current, baseline=None, coverage=None):
    """Only compute a percentage when the available metadata matches."""
    _require(current is not None or coverage is not None,
             "expected a timing report and/or coverage summary")
    warnings = []
    delta = None
    if current is not None:
        counts, timing_cov = _validate(current)
        if baseline is not None:
            older_counts, older_cov = _validate(baseline)
            if counts != older_counts:
                warnings.append("Test or simulation counts differ.")
            if current["versions"] != baseline["versions"]:
                warnings.append("Tool versions differ.")
            if timing_cov is not None and older_cov is not None and timing_cov != older_cov:
                warnings.append("Simulation keys or coverage differ.")
            if not warnings:
                delta = 100 * (current["runs"][1]["wall_s"] / baseline["runs"][1]["wall_s"] - 1)
    else:
        _require(baseline is None, "baseline requires a timing report source")
    if coverage is not None:
        _validate_coverage(coverage)
    result = dict(current=current, baseline=baseline, warnings=warnings, warm_delta_pct=delta)
    if coverage is not None:
        result["coverage"] = coverage
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=None)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--coverage", type=Path,
                        help="Optional coverage_summary.json from tools/neon_verif.py")
    parser.add_argument("--output", type=Path, default=Path("build/sim-report.html"))
    args = parser.parse_args()
    try:
        output = args.output
        _require(output.suffix.lower() in (".html", ".htm"), "expected HTML output")
        source = args.source
        if source is None and args.coverage is None:
            source = Path("build/sim-suite.json")
        for path in (source, args.baseline, args.coverage, TEMPLATE, Path(__file__)):
            if path and (path.resolve() == output.resolve() or
                         output.exists() and output.samefile(path)):
                raise ValueError("output must be distinct from input and tool files")
        current = json.loads(source.read_bytes()) if source is not None else None
        baseline = json.loads(args.baseline.read_bytes()) if args.baseline else None
        _require(not args.baseline or baseline is not None, "invalid baseline")
        coverage = json.loads(args.coverage.read_bytes()) if args.coverage else None
        _require(not args.coverage or coverage is not None, "invalid coverage summary")
        payload = json.dumps(prepare(current, baseline, coverage=coverage), allow_nan=False).translate(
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
