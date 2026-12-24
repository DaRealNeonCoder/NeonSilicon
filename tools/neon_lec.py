"""Prove RTL equivalent to a synthesized or routed Verilog netlist with EQY."""

import argparse
from fnmatch import fnmatchcase
import hashlib
import json
import math
import os
import signal
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


# SKY130 HD physical cells have no functional outputs. Keep tie, delay, and
# clock cells in the design and resolve their functions from Liberty.
PHYSICAL_CELLS = ("fill", "decap", "tapvpwrvgnd", "diode")


def yosys_path(value):
    path = value.resolve(strict=True)
    if not path.is_file() or any(char in str(path) for char in ('"', "\n", "\r", "\\")):
        raise ValueError(f"unsupported source path: {path}")
    return f'"{path}"'


def run_inputs(run_dir, synthesized=False):
    run_dir = run_dir.resolve(strict=True)
    config = json.loads((run_dir / "resolved.json").read_text(encoding="utf-8"))
    top = config["DESIGN_NAME"]
    corner = config["DEFAULT_CORNER"]
    libraries = [path for pattern, paths in config["LIB"].items()
                 if fnmatchcase(corner, pattern) for path in paths]
    libraries.extend(config.get("EXTRA_LIBS") or [])
    rtl = [Path(path) for path in config["VERILOG_FILES"]]
    netlist = run_dir / "final" / "nl" / f"{top}.nl.v"
    if synthesized:
        candidates = sorted(run_dir.glob(f"*-yosys-synthesis/{top}.nl.v"))
        if len(candidates) != 1:
            raise ValueError(f"expected one synthesis netlist for {top}, found {len(candidates)}")
        netlist = candidates[0]
    return top, rtl, netlist, [Path(path) for path in libraries], config


def setup_options(config):
    # Synthesis settings affect the gold design's interface and behavior.
    options = ["-DSYNTHESIS"]
    for define in config.get("VERILOG_DEFINES") or []:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(?:=[A-Za-z_0-9'+-]+)?", define):
            raise ValueError(f"unsupported synthesis define: {define}")
        options.append(f"-D{define}")
    for directory in config.get("VERILOG_INCLUDE_DIRS") or []:
        path = Path(directory).resolve(strict=True)
        if not path.is_dir() or any(char.isspace() or char in '"\\' for char in str(path)):
            raise ValueError(f"unsupported synthesis include directory: {path}")
        options.append(f"-I{path}")
    return " ".join(options)


def parameter_options(parameters):
    options = []
    for value in parameters:
        name, _, literal = value.partition("=")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) or not re.fullmatch(
            r"-?[0-9]+|[0-9]*'[sS]?[bBoOdDhH][A-Fa-f0-9_xXzZ]+", literal
        ):
            raise ValueError(f"unsupported synthesis parameter assignment: {value}")
        options.append(f"-chparam {name} {literal}")
    return " ".join(options)


def run_equiv(run, top, gold, gate, timeout, executable):
    """Prove matched bits with Yosys SAT. Leave every unresolved cell open."""
    commands = []
    for name, frontend in (("gold", gold), ("gate", gate)):
        commands.extend([frontend, "opt_clean -purge", f"rename {top} {name}", f"write_json {name}.json",
                         f"design -stash {name}"])
    commands.extend(["design -copy-from gold gold", "design -copy-from gate gate",
                     "equiv_make gold gate equiv", "hierarchy -top equiv",
                     "check -assert", "opt_merge", "opt_clean -purge", "equiv_simple -short -undef",
                     "write_json checked.json", "equiv_status -assert"])
    (run / "compare.ys").write_text("\n".join(commands) + "\n", encoding="utf-8")
    status = run_tool([executable, "-q", "-l", "compare.log", "-s", "compare.ys"], run, timeout)

    def module(name, key):
        return json.loads((run / f"{name}.json").read_text())["modules"][key]

    try:
        gold_ports = module("gold", "gold")["ports"]
    except (OSError, KeyError, ValueError):
        return status or 1
    try:
        gate_ports = module("gate", "gate")["ports"]
        checked = module("checked", "equiv")
    except (OSError, KeyError, ValueError):
        status = status or 1
        gate_ports = {}
        checked = {"ports": {}, "cells": {}}
    report = output_coverage(gold_ports, gate_ports, checked, status)
    (run / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Output bits: {report['total']}, unresolved: {report['unknown']}")
    return status or int(not report["passed"])


def output_coverage(gold, gate, checked, status):
    def shape(ports):
        return {name: (p["direction"], len(p["bits"]), p.get("offset", 0), p.get("upto", 0))
                for name, p in ports.items()}

    matched = shape(gold) == shape(gate) == shape(checked["ports"])
    proven = set()
    for cell in checked["cells"].values():
        if cell["type"] == "$equiv":
            pins = cell["connections"]
            if pins["A"] == pins["B"] and not set(pins["A"]) & {"x", "z"}:
                proven.update(pins["Y"])
    bits = {}
    for name, port in gold.items():
        if port["direction"] == "input":
            continue
        for i, bit in enumerate(port["bits"]):
            offset = len(port["bits"]) - i - 1 if port.get("upto") else i
            label = f"{name}[{port.get('offset', 0) + offset}]"
            ok = False
            if matched and not status and port["direction"] == "output":
                wire = checked["ports"][name]["bits"][i]
                ok = wire in proven or (bit in ("0", "1") and gate[name]["bits"][i] == bit)
            bits[label] = "proven" if ok else "unknown"
    unknown = list(bits.values()).count("unknown")
    return dict(total=len(bits), unknown=unknown, ports_match=matched, bits=bits,
                passed=bool(bits) and not unknown and not status and matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top")
    parser.add_argument("--run-dir", type=Path, help="LibreLane run containing resolved.json and final/nl")
    parser.add_argument("--synthesized", action="store_true", help="prove the synthesis output of --run-dir")
    parser.add_argument("--engine", choices=("eqy", "dsec", "kepler", "equiv"), default="eqy")
    parser.add_argument("--kepler-python", type=Path, help="Python with the kepler-formal wheel installed")
    parser.add_argument("--scan-disabled", action="store_true", help="tie the gate-side scan_en input low")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--timeout", type=float, default=300, help="equivalence timeout in seconds")
    parser.add_argument("--rtl", type=Path, action="append")
    parser.add_argument("--netlist", type=Path)
    parser.add_argument("--liberty", type=Path, action="append")
    parser.add_argument("--output-dir", type=Path, default=Path("build/lec"))
    grouping = parser.add_mutually_exclusive_group()
    grouping.add_argument("--whole-design", action="store_true", help="merge partitions for changed internal encodings")
    grouping.add_argument("--splitnets", action="store_true", help="split EQY buses including ports before matching")
    parser.add_argument("--jobs", type=int, default=1, help="parallel EQY proof workers")
    parser.add_argument("--vec-pipe2", action="store_true", help="prove vec_add_fp32 handshake feedback together")
    args = parser.parse_args()
    if args.jobs < 1 or (args.engine != "eqy" and (args.jobs != 1 or args.splitnets)):
        parser.error("--jobs must be positive and --jobs/--splitnets require EQY")
    if args.whole_design and args.engine == "equiv":
        parser.error("--whole-design is unavailable for per-bit equiv")
    executables = {"eqy": "eqy", "dsec": "yosys-abc", "kepler": "kepler-formal", "equiv": "yosys"}
    executable = shutil.which(executables[args.engine])
    if args.engine == "kepler" and args.kepler_python:
        executable = str(args.kepler_python.absolute())
    if not executable:
        parser.error(f"{executables[args.engine]} is unavailable")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if args.synthesized and not args.run_dir:
        parser.error("--synthesized requires --run-dir")
    try:
        top, sources, netlist, libraries = args.top, args.rtl, args.netlist, args.liberty
        config = {}
        if args.run_dir:
            run_top, run_rtl, run_netlist, run_liberty, config = run_inputs(args.run_dir, args.synthesized)
            if top and top != run_top:
                raise ValueError(f"run design is {run_top}, requested {top}")
            top, sources = run_top, sources or run_rtl
            netlist, libraries = netlist or run_netlist, libraries or run_liberty
        if not (top and sources and netlist and libraries):
            raise ValueError("supply --run-dir or all of --top, --rtl, --netlist and --liberty")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", top):
            raise ValueError("top must be a simple Verilog identifier")
        rtl = " ".join(yosys_path(path) for path in sources)
        gate_path = netlist
        netlist = yosys_path(gate_path)
        liberty = "\n".join(f"read_liberty -ignore_miss_func {yosys_path(path)}" for path in libraries)
        options = setup_options(config)
        params = parameter_options(args.param or config.get("SYNTH_PARAMETERS") or [])
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    physical_types = " ".join(f"t:sky130_fd_sc_hd__{cell}_*" for cell in PHYSICAL_CELLS)
    partition = f"[partition {top}]\nname whole *\n" if args.whole_design else ""
    if args.vec_pipe2:
        if top != "vec_add_fp32" or args.engine != "eqy":
            parser.error("--vec-pipe2 requires EQY and vec_add_fp32")
        # Keep feedback across ready and valid within one induction problem.
        partition += f"[partition {top}]\nname handshake g_pipe2.mid_valid\nname handshake in_ready\nname handshake out_valid\n"
    gold = f"""{liberty}
read_verilog -sv {options} {rtl}
delete {physical_types}
hierarchy -check -top {top} {params}
"""
    gate = f"""{liberty}
read_verilog {netlist}
delete {physical_types}
"""
    if args.scan_disabled:
        gate += f"""hierarchy -check -top {top}
select -assert-count 1 {top}/i:scan_en
delete -input {top}/i:scan_en
cd {top}
connect -set scan_en 1'b0
cd ..
"""
    prep = f"""hierarchy -check -top {top}
prep -flatten -top {top}
select -assert-none A:blackbox
check -assert
memory_map
async2sync
opt_expr -undriven
opt_clean
check -assert
"""
    sat = "" if args.whole_design else "[strategy sat]\nuse sat\ndepth 5\n"
    header = "[options]\nsplitnets on\n" if args.splitnets else ""
    script = f"""{header}[gold]
{gold}
[gate]
{gate}
[script]
{prep}
{partition}
{sat}
[strategy sby]
use sby
engine abc pdr
"""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{top}-", dir=args.output_dir)).resolve()
    config = run / "proof.eqy"
    config.write_text(script, encoding="utf-8")
    inputs = [*sources, gate_path, *libraries]
    if args.run_dir:
        inputs.append(args.run_dir / "resolved.json")
    with (run / "inputs.sha256").open("w", encoding="utf-8") as stream:
        for source in inputs:
            path = source.resolve(strict=True)
            with path.open("rb") as contents:
                digest = hashlib.file_digest(contents, "sha256").hexdigest()
            stream.write(f"{digest}  {path}\n")

    print(f"Formal proof artifacts: {run}", flush=True)
    if args.engine == "equiv":
        return run_equiv(run, top, gold + prep, gate + prep, args.timeout, executable)
    if args.engine == "dsec":
        from neon_lec_dsec import run_dsec

        return run_dsec(run, gold + prep, gate + prep, timeout=args.timeout, abc=executable)
    if args.engine == "kepler":
        from neon_lec_kepler import run_kepler

        for design, commands in (("gold", gold), ("gate", gate)):
            frontend = run / f"{design}.ys"
            frontend.write_text(commands + prep + f"write_verilog -noattr {design}.v\n", encoding="utf-8")
            result = run_tool(["yosys", "-q", "-Q", "-T", "-l", f"{design}.log", "-s", frontend.name], run, args.timeout)
            if result:
                return result
        return run_kepler(executable, top, run / "gold.v", run / "gate.v", run, args.timeout, python_api=bool(args.kepler_python))

    command = [executable, "-j", str(args.jobs), "-d", str(run / "work"), str(config)]
    result = run_tool(command, None, args.timeout)
    return result or (0 if (run / "work" / "PASS").is_file() else 1)


def proof_process_groups(pid):
    """Collect detached descendant groups that EQY's local job scheduler creates."""
    groups = {pid}
    seen = set()
    pending = [pid]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            groups.add(os.getpgid(current))
        except ProcessLookupError:
            continue
        for children in Path(f"/proc/{current}/task").glob("*/children"):
            try:
                pending.extend(int(child) for child in children.read_text().split())
            except ProcessLookupError:
                continue
            except FileNotFoundError:
                continue
    return groups


def run_tool(command, cwd, timeout):
    # EQY can spawn Yosys, SymbiYosys and solvers. Stop the whole job on timeout.
    with subprocess.Popen(command, cwd=cwd, start_new_session=True) as process:
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            groups = proof_process_groups(process.pid)
            for group in [process.pid, *(groups - {process.pid})]:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            if isinstance(error, KeyboardInterrupt):
                raise
            print(f"Tool timed out after {timeout:g} seconds", flush=True)
            return 124


if __name__ == "__main__":
    raise SystemExit(main())
