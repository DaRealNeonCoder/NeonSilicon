"""Mark the throughput/cost Pareto frontier for each concurrency in one neonExplore sweep."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


def _positive(obj, key, *, integer=False):
    value = obj.get(key)
    if type(value) not in (int, float) or value <= 0 or (integer and type(value) is not int):
        raise ValueError(f"{key} must be a positive {'integer' if integer else 'number'}")
    # Optuna stores objectives as doubles. Avoid collapsing distinct integers.
    if type(value) is int and value > 2**53:
        raise ValueError(f"{key} exceeds exact integer range")
    return value


def analyze(report, *, quiet=False):
    """Copy rows in source order and mark all undominated designs, including ties."""
    if not isinstance(report, dict) or report.get("kind") != "SRAM analytical projections":
        raise ValueError("expected a neonExplore SRAM analytical projections report")
    inputs, rows = report.get("inputs"), report.get("results")
    if not isinstance(inputs, dict) or not isinstance(rows, list):
        raise ValueError("expected inputs object and results array")
    # Reject NaN and infinities even in metadata retained for the HTML report.
    json.dumps(report, allow_nan=False)
    _positive(inputs, "context", integer=True)
    _positive(inputs, "ghz")
    if inputs.get("streams") is not None:
        _positive(inputs, "streams", integer=True)
    cohorts = defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"results[{index}] must be an object")
        streams = _positive(row, "streams", integer=True)
        if inputs.get("streams") is not None and streams != inputs["streams"]:
            raise ValueError(f"results[{index}] conflicts with fixed stream count")
        cohorts[streams].append((index, _positive(row, "aggregate_tps"), _positive(row, "usd")))

    results = [dict(row, pareto=False) for row in rows]
    if cohorts:
        try:
            import optuna
        except ImportError as exc:
            raise RuntimeError("install with python3 -m pip install -r tools/requirements-frontier.txt") from exc
        if quiet:
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        for streams, cohort in cohorts.items():
            study = optuna.create_study(study_name=f"{streams}-streams", directions=["maximize", "minimize"])
            study.add_trials([
                optuna.trial.create_trial(values=[rate, cost], user_attrs={"index": index})
                for index, rate, cost in cohort
            ])
            for trial in study.best_trials:
                results[trial.user_attrs["index"]]["pareto"] = True
    return dict(report, results=results)


def _html(report):
    template = Path(__file__).with_name("frontier.html").read_text(encoding="utf-8")
    if template.count("__REPORT_JSON__") != 1:
        raise ValueError("expected one __REPORT_JSON__ marker in frontier.html")
    # HTML parses script end tags even inside application/json string values.
    payload = json.dumps(report, allow_nan=False).translate(
        str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026"})
    )
    return template.replace("__REPORT_JSON__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSON from neon_explore.py --output")
    parser.add_argument("--output", type=Path, help="annotated JSON (default build/frontier.json unless --html)")
    parser.add_argument("--html", type=Path, help="self-contained HTML report")
    args = parser.parse_args()
    if not args.output and not args.html:
        args.output = Path("build/frontier.json")
    try:
        raw = args.source.read_bytes()
        paths = [args.source]
        for path in filter(None, (args.output, args.html)):
            if any(path.resolve() == p.resolve() or
                   (path.exists() and p.exists() and path.samefile(p)) for p in paths):
                raise ValueError("source, JSON and HTML paths must be distinct")
            if path.is_dir():
                raise ValueError(f"expected an output file, got directory {path}")
            paths.append(path)
        report = analyze(json.loads(raw), quiet=True)
        report["source_sha256"] = sha256(raw).hexdigest()
        if args.html:
            html = _html(report)
            args.html.parent.mkdir(parents=True, exist_ok=True)
            args.html.write_text(html, encoding="utf-8")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        rows = report["results"]
        counts = {row["streams"] for row in rows}
        print(f"{sum(row['pareto'] for row in rows)}/{len(rows)} designs on Pareto frontiers "
              f"across {len(counts)} stream counts")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
