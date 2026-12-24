"""Screen SKY130 HD drive-strength edits with OpenSTA and fixed routed parasitics."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import subprocess

if __package__:
    from . import neon_triage as triage, neon_pdk as pdk
    from .neon_corner_diff import CORNER
else:
    import neon_triage as triage
    import neon_pdk as pdk
    from neon_corner_diff import CORNER

INSTANCE = re.compile(r"(?m)^[ \t]*(sky130_fd_sc_hd__\w+?_(\d+))\s+(\S+)\s*\(")
CELL = re.compile(r'\bcell\s*\(\s*"(sky130_fd_sc_hd__\w+)"\s*\)')


def resize(text, checks, cells, target, steps, instances=None):
    # Select only unambiguous cell outputs, never a guessed input driver.
    drivers = {r["outputs"][0].rsplit("/", 1)[0] for r in checks[target]
               if len(r["outputs"]) == 1}
    if instances:
        drivers = set(instances)
    edits = {}
    replacements = []
    for match in INSTANCE.finditer(text):
        old, size, inst = match.groups()
        if inst not in drivers:
            continue
        if inst in edits or old not in cells:
            raise ValueError(f"ambiguous or unknown cell {inst} {old}")
        family = old.rsplit("_", 1)[0]
        choices = sorted((int(c.split("_")[-1]), c) for c in cells
                         if c.rsplit("_", 1)[0] == family and c.split("_")[-1].isdigit()
                         and int(c.split("_")[-1]) > int(size))
        if choices:
            new = choices[min(steps, len(choices)) - 1][1]
            edits[inst] = dict(before=old, after=new)
            replacements.append((*match.span(1), new))
    if not edits:
        raise ValueError("no eligible higher-drive SKY130 HD cells")
    if instances and drivers != edits.keys():
        raise ValueError(f"unavailable sizing edits: {sorted(drivers - edits.keys())}")
    for start, end, new in reversed(replacements):
        text = text[:start] + new + text[end:]
    return text, edits, sorted(drivers - edits.keys())


def parse_sta(log):
    result = {"slew": 0, "cap": 0, "fanout": 0}
    kind = None
    for line in log.splitlines():
        text = line.strip()
        if text.startswith(("Error:", "Fatal:")):
            raise ValueError(text)
        if text.startswith("Warning:") and not re.search(
                r"module sky130_fd_sc_hd__(?:fill|tapvpwrvgnd)_\d+ not found", text):
            raise ValueError(text)
        if text in triage.KIND:
            kind = triage.KIND[text]
        elif "(VIOLATED)" in text:
            if not kind or not triage.PIN.fullmatch(text):
                raise ValueError(f"unknown check row {line}")
            result[kind] += 1
        elif match := re.fullmatch(rf"worst slack (min|max)\s+({triage.NUM})", text):
            result["setup_ns" if match[1] == "max" else "hold_ns"] = float(match[2])
    if not log.rstrip().endswith("NEON_STA_DONE") or result.keys() != CORNER.keys():
        raise ValueError("missing STA completion or slack")
    if not all(map(math.isfinite, result.values())):
        raise ValueError("nonfinite result")
    return result


def quoted(path):
    value = path.resolve().as_posix()
    if any(c in value for c in "{}\r\n"):
        raise ValueError(f"unsupported Tcl path: {path}")
    return "{" + value + "}"


def measure(exe, out, netlist, sdc, spef, lib, top, name):
    script = out / f"{name}.tcl"
    script.write_text(f"""read_liberty {quoted(lib)}
read_verilog {quoted(netlist)}
link_design {top}
read_sdc {quoted(sdc)}
read_spef {quoted(spef)}
set_propagated_clock [all_clocks]
report_worst_slack -max -digits 7
report_worst_slack -min -digits 7
report_check_types -max_slew -max_cap -max_fanout -violators -digits 7
puts NEON_STA_DONE
exit
""")
    proc = subprocess.run([exe, "-no_init", "-exit", str(script)], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    log = script.with_suffix(".log")
    log.write_text(proc.stdout)
    if proc.returncode:
        raise ValueError(f"OpenSTA failed, see {log}")
    try:
        return parse_sta(proc.stdout)
    except ValueError as error:
        raise ValueError(f"{log}: {error}") from error


def validate(row, metrics, corner):
    for key, base in CORNER.items():
        expected = metrics.get(f"{base}__corner:{corner}")
        if type(expected) not in (int, float) or not math.isclose(
                row[key], expected, abs_tol=0.00001 if key.endswith("_ns") else 0, rel_tol=0):
            raise ValueError(f"{corner} {key}: replay={row[key]}, reference={expected}")


def recover_load(text, config, top):
    """Recover the uniform load rounded by write_sdc for LibreLane's base.sdc."""
    if config.get("DESIGN_NAME") != top or config.get("SIGNOFF_SDC_FILE"):
        raise ValueError("expected matching design and default signoff SDC")
    load = config.get("OUTPUT_CAP_LOAD")
    if type(load) not in (int, float) or not math.isfinite(load) or load < 0:
        raise ValueError("invalid OUTPUT_CAP_LOAD")
    pf = Decimal(str(load)) / 1000

    def replace(m):
        if abs(Decimal(m[2]) - pf) > Decimal("0.00005"):
            raise ValueError("SDC pin load differs by more than rounding")
        return m[1] + format(pf, "f")

    updated, count = re.subn(r"(?m)^(set_load -pin_load )(\d+\.\d+)(?= \[get_ports )", replace, text)
    if not count or count != len(re.findall(r"(?m)^\s*set_load\b", text)):
        raise ValueError("expected uniform exported output loads")
    return updated


def run(args):
    if not re.fullmatch(r"[A-Za-z_]\w*", args.top) or args.steps < 1:
        raise ValueError("invalid top or drive increment")
    views = pdk.resolve("sky130A", args.root)
    if views["problems"]:
        raise ValueError(str(views["problems"]))
    libs = {key: Path(value[0]) for key, value in views["liberty"].items()}
    metrics = json.loads(args.metrics.read_text())
    report = triage.analyze(args.stage, metrics)
    triage.trace_nets(report, args.layout, Path(views["lef"][0]))
    corners = {f"{rc}_{pvt}": (rc, lib) for rc in ("max", "nom", "min") for pvt, lib in libs.items()}
    if set(report["corners"]) != corners.keys():
        raise ValueError("expected all nine SKY130 HD corners")
    cells = set.intersection(*(set(CELL.findall(lib.read_text())) for lib in libs.values()))
    original = args.inputs / f"{args.top}.nl.v"
    sdc = args.inputs / f"{args.top}.sdc"
    text, edits, skipped = resize(original.read_text(), report["checks"], cells, args.target,
                                  args.steps, args.instance)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.resolved:
        recovered = recover_load(sdc.read_text(), json.loads(args.resolved.read_text()), args.top)
        sdc = args.out / "precision.sdc"
        sdc.write_text(recovered)
    candidate = args.out / f"{args.top}.trial.v"
    candidate.write_text(text)
    results = dict(top=args.top, target=args.target, edits=edits, skipped=skipped, sdc=str(sdc),
                   measurement="fixed_spef_estimate", physical_checks="not_run",
                   corners={}, regressions=[])
    for corner, (rc, lib) in corners.items():
        spef = args.inputs / f"{args.top}.{rc}.spef"
        before = measure(args.sta, args.out, original, sdc, spef, lib, args.top, corner + ".baseline")
        validate(before, metrics, corner)
        after = measure(args.sta, args.out, candidate, sdc, spef, lib, args.top, corner + ".trial")
        results["corners"][corner] = dict(before=before, after=after)
        for key in CORNER:
            if key.endswith("_ns"):
                worse = after[key] < min(before[key], 0)
            else:
                worse = after[key] > before[key]
            if worse:
                results["regressions"].append([corner, key])
    (args.out / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{args.top}: {len(edits)} edits, {len(results['regressions'])} worsened checks")
    for key in CORNER:
        worst = min if key.endswith("_ns") else max
        print(key, *(worst(r[side][key] for r in results["corners"].values())
                     for side in ("before", "after")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("top")
    for opt in ("stage", "metrics", "inputs", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--def", dest="layout", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--resolved", type=Path, help="recover base.sdc load precision from resolved.json")
    parser.add_argument("--target", choices=["setup", "slew", "cap"], required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--instance", action="append", help="override automatic drivers with named path cells")
    parser.add_argument("--sta", default="sta")
    try:
        run(parser.parse_args())
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
