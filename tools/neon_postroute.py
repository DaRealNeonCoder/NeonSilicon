"""Extract a SKY130 HD routed database and measure nine OpenSTA corners."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from .neon_pdk import resolve, PROFILES
    from .neon_sizing import measure, quoted, parse_sta, validate
    from .neon_corner_diff import CORNER, TIMING
else:
    from neon_pdk import resolve, PROFILES
    from neon_sizing import measure, quoted, parse_sta, validate
    from neon_corner_diff import CORNER, TIMING

RC = ("min", "nom", "max")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def spef_inventory(files, top):
    if set(files) != set(RC):
        raise ValueError("need min, nom and max SPEFs")
    reference = None
    inventory = {}
    for rc, path in files.items():
        names, nets = {}, set()
        design = active = None
        with path.open() as stream:
            for line in stream:
                if not line.startswith("*"):
                    continue
                key, *args = line.split()
                if key == "*DESIGN":
                    if design is not None or len(args) != 1 or args[0].strip('"') != top:
                        raise ValueError(f"{path}: unexpected SPEF design")
                    design = top
                elif key[1:].isdigit() and len(args) == 1:
                    names[key] = args[0]
                elif key == "*D_NET":
                    if active or len(args) < 2:
                        raise ValueError(f"{path}: malformed net")
                    active = names.get(args[0], args[0])
                    if active in nets or re.fullmatch(r"\*\d+", active):
                        raise ValueError(f"{path}: duplicate or unresolved net {active}")
                    nets.add(active)
                elif key == "*END":
                    if active is None:
                        raise ValueError(f"{path}: unexpected net terminator")
                    active = None
        if not design or not nets or active:
            raise ValueError(f"{path}: incomplete SPEF")
        if reference is not None and reference != nets:
            raise ValueError(f"{path}: {len(reference ^ nets)} nets differ across extractions")
        reference = nets
        inventory[rc] = dict(nets=len(nets), sha256=digest(path))
    return inventory


def extract(exe, odb, top, out, rc, rules):
    tcl = out / f"extract_{rc}.tcl"
    spef = out / f"{rc}.spef"
    netlist = f"write_verilog {quoted(out / 'routed.v')}" if rc == "nom" else ""
    tcl.write_text(f"""read_db {quoted(odb)}
if {{[[ord::get_db_block] getName] ne "{top}"}} {{error "top mismatch"}}
if {{![design_is_routed]}} {{error "unrouted design"}}
{netlist}
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file {quoted(rules)}
write_spef {quoted(spef)}
puts NEON_EXTRACTION_DONE
""")
    log = tcl.with_suffix(".log")
    with log.open("w") as output:
        proc = subprocess.run([exe, "-no_init", "-exit", str(tcl)], stdout=output,
                              stderr=subprocess.STDOUT, timeout=600)
    text = log.read_text(errors="replace")
    if proc.returncode or "[ERROR " in text or "NEON_EXTRACTION_DONE" not in text.splitlines():
        raise ValueError(f"extraction failed, see {log}")
    return spef


def summarize(rows, expected):
    if len(rows) != 9 or set(rows) != set(expected):
        raise ValueError("expected all nine corners")
    worst = {}
    for key in CORNER:
        pick = min if key in TIMING else max
        corner = pick(rows, key=lambda name: rows[name][key])
        value = rows[corner][key]
        worst[key] = dict(corner=corner, value=value,
                          passed=value >= 0 if key in TIMING else value == 0)
    return worst


def check_archive(top, inputs, logs, metrics):
    """Reconcile the prior routed baseline only, never the trial with reused SPEFs."""
    files = {rc: inputs / f"{top}.{rc}.spef" for rc in RC}
    inventory = spef_inventory(files, top)
    reference = json.loads(metrics.read_text())
    if not isinstance(reference, dict):
        raise ValueError("expected a LibreLane metrics object")
    expected = {f"{rc}_{pvt}" for rc in RC for pvt in PROFILES["sky130A"][2]}
    rows = {}
    actual = {k.split("__corner:", 1)[1] for k in reference if "__corner:" in k
              and k.split("__corner:", 1)[0] in CORNER.values()}
    if actual != expected:
        raise ValueError("reference corner set differs from SKY130 HD")
    for corner in sorted(expected):
        log = logs / f"{corner}.baseline.log"
        script = log.with_suffix(".tcl").read_text()
        rc = corner.split("_", 1)[0]
        for command, name in (("read_spef", files[rc].name), ("read_verilog", f"{top}.nl.v")):
            args = re.findall(rf"^{command}\s+(.+)$", script, re.M)
            if len(args) != 1 or Path(args[0].strip('{}"')).name != name:
                raise ValueError(f"{log}: expected {name}")
        if re.findall(r"^link_design\s+(\S+)", script, re.M) != [top]:
            raise ValueError(f"{log}: wrong top")
        row = parse_sta(log.read_text())
        validate(row, reference, corner)
        rows[corner] = row
    return dict(top=top, measurement="archived_baseline", spef=inventory,
                reference_sha256=digest(metrics), corners=rows, worst=summarize(rows, expected))


def run(args):
    if not re.fullmatch(r"[A-Za-z_]\w*", args.top):
        raise ValueError("invalid design name")
    views = resolve("sky130A", args.root)
    if views["problems"]:
        raise ValueError(str(views["problems"]))
    libs = {k: Path(v[0]) for k, v in views["liberty"].items()}
    rules = {rc: Path(views["root"]) / "libs.tech/openlane" /
             f"rules.openrcx.sky130A.{rc}.calibre" for rc in RC}
    sources = dict(odb=args.odb, sdc=args.sdc, **rules, **libs)
    hashes = {k: digest(path) for k, path in sources.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    files = {rc: extract(args.openroad, args.odb, args.top, args.out, rc, rules[rc]) for rc in RC}
    inventory = spef_inventory(files, args.top)
    rows = {}
    for rc in RC:
        for pvt, lib in libs.items():
            corner = f"{rc}_{pvt}"
            rows[corner] = measure(args.sta, args.out, args.out / "routed.v", args.sdc,
                                   files[rc], lib, args.top, corner)
    if any(digest(path) != hashes[k] for k, path in sources.items()):
        raise ValueError("input changed during extraction or STA")
    worst = summarize(rows, {f"{rc}_{pvt}" for rc in RC for pvt in libs})
    result = dict(top=args.top, measurement="post_route_extracted", physical_checks="not_run",
                  input_sha256=hashes, spef=inventory, corners=rows, worst=worst,
                  electrical_pass=all(r["passed"] for r in worst.values()))
    (args.out / "electrical.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(worst, indent=2))
    return int(not result["electrical_pass"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    archived = sub.add_parser("archive", help="verify saved baseline logs, SPEFs and final metrics")
    archived.add_argument("top")
    for name in ("inputs", "logs", "metrics", "output"):
        archived.add_argument(name, type=Path)
    fresh = sub.add_parser("extract", help="run OpenRCX and OpenSTA on a routed database")
    fresh.add_argument("top")
    for name in ("odb", "sdc", "out"):
        fresh.add_argument(name, type=Path)
    fresh.add_argument("--root", type=Path)
    fresh.add_argument("--sta", default="sta")
    fresh.add_argument("--openroad", default="openroad")
    try:
        args = parser.parse_args()
        if args.command == "archive":
            result = check_archive(args.top, args.inputs, args.logs, args.metrics)
            with args.output.open("x") as stream:
                json.dump(result, stream, indent=2)
            print(args.top, "baseline matched", len(result["corners"]), "corners")
            return 0
        return run(args)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
