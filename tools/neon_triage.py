"""Rank LibreLane post-PnR violations by check and trace each to a report line."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PATH = re.compile(rf"\[(setup|hold)(?: [^]]+)?\]\s+(.+?)\s+->\s+(.+?)\s+:\s+({NUM})")
PIN = re.compile(rf"(\S+)\s+({NUM})\s+({NUM})(?:\s+({NUM}))?\s+\(VIOLATED\)")
KIND = {"max slew": "slew", "max fanout": "fanout", "max capacitance": "cap", "max cap": "cap"}
KEYS = {"setup": "timing__setup_vio__count", "hold": "timing__hold_vio__count",
        **{k: f"design__max_{k}_violation__count" for k in KIND.values()}}


def read_corner(directory):
    timing = directory / "violator_list.rpt"
    checks = directory / "checks.rpt"
    rows = []
    lines = timing.read_text().splitlines()
    if not any(s.strip() == "Violator List" for s in lines):
        raise ValueError(f"{timing}: missing Violator List header")
    for n, line in enumerate(lines, 1):
        text = line.strip()
        if not text or text == "Violator List" or not text.strip("="):
            continue
        match = PATH.fullmatch(text)
        if not match:
            raise ValueError(f"{timing}:{n}: invalid timing row")
        kind, start, end, slack = match.groups()
        rows.append((kind, start, end, dict(slack=float(slack), source=f"{timing}:{n}")))

    kind = None
    totals = {}
    for n, line in enumerate(checks.read_text().splitlines(), 1):
        text = line.strip()
        if text in KIND:
            kind = KIND[text]
        elif count := re.fullmatch(r"max (slew|cap|fanout) violation count (\d+)", text):
            totals[count[1]] = int(count[2])
        elif not text.strip("=") and text:
            kind = None
        elif "(VIOLATED)" in text and "slack (" not in text:
            match = PIN.fullmatch(text)
            if not kind or not match:
                raise ValueError(f"{checks}:{n}: unknown electrical row")
            pin, limit, actual, slack = match.groups()
            # OpenSTA omits the slack field on some one-load overruns.
            margin = float(slack) if slack else float(limit) - float(actual)
            rows.append((kind, pin, None, dict(slack=margin, limit=float(limit),
                                               actual=float(actual), source=f"{checks}:{n}")))
    if totals.keys() != set(KIND.values()):
        raise ValueError(f"{checks}: incomplete violation totals")
    return rows, totals


def analyze(stage, metrics=None):
    dirs = sorted(p for p in stage.iterdir() if p.is_dir() and
                  any((p / f).exists() for f in ("checks.rpt", "violator_list.rpt")))
    if not dirs:
        raise ValueError(f"{stage}: no corner reports")
    if metrics is not None:
        expected = {k.split("__corner:", 1)[1] for k in metrics if "__corner:" in k
                    and k.split("__corner:", 1)[0] in KEYS.values()}
        if expected != {p.name for p in dirs}:
            raise ValueError("corner set differs from metrics")
    groups = defaultdict(dict)
    for directory in dirs:
        corner = directory.name
        counts = Counter()
        rows, totals = read_corner(directory)
        for kind, pin, end, item in rows:
            if item["slack"] > 0 or not all(math.isfinite(item[k]) for k in item if k != "source"):
                raise ValueError(f"{item['source']}: invalid violation slack")
            counts[kind] += 1
            hits = groups[kind, pin, end]
            if corner not in hits or item["slack"] < hits[corner]["slack"]:
                hits[corner] = item
        for kind, key in KEYS.items():
            if kind in totals and counts[kind] != totals[kind]:
                raise ValueError(f"{corner}: {kind} rows disagree with checks.rpt")
            if metrics is not None:
                value = metrics.get(f"{key}__corner:{corner}")
                if type(value) not in (int, float) or value != counts[kind]:
                    raise ValueError(f"{corner}: {counts[kind]} {kind} rows, metrics={value}")
    result = {kind: [] for kind in KEYS}
    for (kind, pin, end), hits in groups.items():
        worst = min(hits, key=lambda c: hits[c]["slack"])
        result[kind].append(dict(pin=pin, endpoint=end, worst_corner=worst,
                                 slack=hits[worst]["slack"], evidence=hits))
    for items in result.values():
        items.sort(key=lambda r: (r["slack"], r["pin"], r["endpoint"]))
    return dict(corners=[p.name for p in dirs], checks=result)


def trace_nets(report, layout, lef):
    """Resolve ordinary signal connections from an OpenROAD DEF and cell LEF."""
    directions = {}
    macro = pin = None
    with lef.open() as stream:
        for line in stream:
            words = line.split()
            if len(words) < 2:
                continue
            if words[0] == "MACRO":
                macro, pin = words[1], None
            elif words[0] == "PIN":
                pin = words[1]
            elif words[0] == "DIRECTION" and macro and pin:
                directions[macro, pin] = words[1].rstrip(";")
            elif words[0] == "END" and words[1] == pin:
                pin = None
    if not directions:
        raise ValueError(f"{lef}: no cell pin directions")
    text = layout.read_text()

    def section(name):
        part = re.search(rf"^{name}\s+\d+\s*;(.*?)^END {name}\b", text, re.M | re.S)
        if not part:
            raise ValueError(f"{layout}: missing {name}")
        return part[1]

    cells = dict(re.findall(r"^\s*-\s+(\S+)\s+(\S+)", section("COMPONENTS"), re.M))
    wanted = {r["pin"] for rows in report["checks"].values() for r in rows}
    lookup = {}
    for entry in re.split(r"^\s*-\s+", section("NETS"), flags=re.M)[1:]:
        name = entry.split(None, 1)[0]
        ports = re.findall(r"\(\s*(\S+)\s+(\S+)\s*\)", entry.partition("+")[0])
        pins = {p if inst == "PIN" else f"{inst}/{p}" for inst, p in ports}
        if not wanted.intersection(pins):
            continue
        drivers = [f"{inst}/{p}" for inst, p in ports if inst != "PIN"
                   and directions.get((cells.get(inst), p)) == "OUTPUT"]
        for target in wanted.intersection(pins):
            if target in lookup:
                raise ValueError(f"{target}: ambiguous net")
            lookup[target] = dict(net=name, outputs=drivers)
    if wanted and not lookup:
        raise ValueError(f"{layout}: no reported pins matched the DEF")
    for rows in report["checks"].values():
        for row in rows:
            row.update(lookup.get(row["pin"], dict(net=None, outputs=[])))


def render(report, top):
    print(f"{len(report['corners'])} corners")
    for kind, rows in report["checks"].items():
        print(f"{kind}: {len(rows)} unique {'paths' if kind in ('setup','hold') else 'pins'}")
        if rows and rows[0]["endpoint"]:
            print("  launch pins:", Counter(r["pin"] for r in rows).most_common(top))
        if rows and "net" in rows[0]:
            nets = Counter(r["net"] for r in rows)
            print(f"  {len(nets.keys() - {None})} nets, {nets[None]} unmatched rows")
        for row in rows[:top]:
            worst = row["worst_corner"]
            end = f" -> {row['endpoint']}" if row["endpoint"] else ""
            if row.get("net"):
                end += f" net={row['net']} outputs={','.join(row['outputs']) or '?'}"
            print(f"  {row['slack']:.6g}  {row['pin']}{end}  {len(row['evidence'])} corners"
                  f"  {worst}  {row['evidence'][worst]['source']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, help="one *-openroad-stapostpnr directory")
    parser.add_argument("--metrics", type=Path, help="cross-check final metrics.json")
    parser.add_argument("--def", dest="layout", type=Path, help="routed OpenROAD DEF")
    parser.add_argument("--lef", type=Path, help="standard cell LEF")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    if bool(args.layout) != bool(args.lef):
        parser.error("supply --def and --lef together")
    try:
        metrics = None
        if args.metrics:
            metrics = json.loads(args.metrics.read_text(encoding="utf-8-sig"))
            if not isinstance(metrics, dict):
                raise ValueError("expected metrics object")
        report = analyze(args.stage, metrics)
        if args.layout:
            trace_nets(report, args.layout, args.lef)
        if args.json:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            render(report, args.top)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
