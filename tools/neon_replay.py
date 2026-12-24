"""Replay SKY130 sizing edits on a copy of the baseline layout in OpenROAD."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import time

if __package__:
    from .neon_eco import _tcl_route_snapshot, _tcl_ripup_changed, _tcl_legalize_local
    from .neon_sizing import quoted
    from .neon_pdk import resolve
else:
    from neon_eco import _tcl_route_snapshot, _tcl_ripup_changed, _tcl_legalize_local
    from neon_sizing import quoted
    from neon_pdk import resolve


def swaps(edits):
    if not edits:
        raise ValueError("empty edit list")
    lines = []
    for inst, change in edits.items():
        old, new = change["before"], change["after"]
        if not re.fullmatch(r"[a-zA-Z0-9_]+", inst):
            raise ValueError(f"unsupported instance name {inst}")
        cells = [re.fullmatch(r"(sky130_fd_sc_hd__\w+)_(\d+)", cell) for cell in (old, new)]
        if not all(cells) or cells[0][1] != cells[1][1] or int(cells[0][2]) >= int(cells[1][2]):
            raise ValueError(f"unexpected drive change for {inst}")
        lines.append(f"""set inst [$_blk findInst {inst}]
if {{$inst eq "NULL" || [[$inst getMaster] getName] ne "{old}"}} {{error "baseline mismatch at {inst}"}}
set master [[ord::get_db] findMaster {new}]
if {{$master eq "NULL" || ![$inst swapMaster $master]}} {{error "swap failed at {inst}"}}""")
    return "\n".join(lines)


def route_records(path):
    """Compare OpenROAD's serialized routes, ignoring whitespace and branch order."""
    section = re.search(r"^NETS\s+(\d+)\s*;(.*?)^END NETS\b", path.read_text(), re.M | re.S)
    if not section:
        raise ValueError(f"missing NETS in {path}")
    nets = {}
    for item in re.split(r"^\s*-\s+", section[2], flags=re.M)[1:]:
        name = item.split(None, 1)[0]
        route = re.search(r"\+\s+(ROUTED|FIXED|COVER)\s+([^+;]+)", item)
        nets[name] = sorted(" ".join(branch.split()) for branch in
                            re.split(r"\s+NEW\s+", route[2])) if route else []
    if len(nets) != int(section[1]):
        raise ValueError(f"net count mismatch in {path}")
    return nets


def audit(out):
    lines = (out / "openroad.log").read_text(errors="replace").splitlines()
    selected = {line.split(" ", 1)[1] for line in lines if line.startswith("NEON_SELECTED_NET ")}
    guide = (out / "changes.guide").read_text().splitlines()
    guided = {guide[i-1].strip() for i, s in enumerate(guide) if i and s.strip() == "("}
    if not selected or guided != selected:
        raise ValueError(f"guide mismatch: missing {selected-guided}, unexpected {guided-selected}")
    report = dict(selected=sorted(selected), detailed=False)
    if "NEON_REPLAY_DONE" in lines:
        before = route_records(out / "before.def")
        after = route_records(out / "routed.def")
        if before.keys() != after.keys() or not selected <= before.keys():
            raise ValueError("signal net inventory changed")
        changed = {n for n in before if before[n] != after[n]}
        report.update(detailed=True, changed=sorted(changed),
                      changed_outside_selection=sorted(changed - selected))
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def available_mib(path=Path("/proc/meminfo")):
    match = re.search(r"^MemAvailable:\s+(\d+) kB", path.read_text(), re.M)
    if not match:
        raise ValueError(f"MemAvailable missing from {path}")
    return int(match[1]) // 1024


@contextmanager
def replay_slot(parent, minimum, concurrent=False, interval=15):
    """Serialize new runs within an output root. Also detect pre-lock replays."""
    if concurrent:
        yield
        return
    import fcntl
    parent = parent.resolve()
    with (parent / ".neon-replay.lock").open("a") as lock:
        print(f"Waiting for replay slot in {parent}", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            busy = []
            for entry in Path("/proc").glob("[0-9]*/cwd"):
                try:
                    cwd = entry.readlink()
                    if cwd.parent != parent or not (cwd / "replay.tcl").is_file():
                        continue
                    cmd = (entry.parent / "cmdline").read_bytes().split(b"\0")
                    if b"replay.tcl" in cmd and b"-exit" in cmd:
                        busy.append(cwd.name)
                except OSError:
                    continue
            free = available_mib() if minimum else None
            if not busy and (not minimum or free >= minimum):
                break
            print(f"Waiting for sibling replays {busy}, available MiB {free}", flush=True)
            time.sleep(interval)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--openroad", default="openroad")
    parser.add_argument("--global-only", action="store_true", help="stop after validating global route selection")
    parser.add_argument("--min-free-mib", type=int, default=0, help="Linux MemAvailable required before detailed routing")
    parser.add_argument("--parallel", action="store_true", help="allow concurrent detailed replays in this output root")
    args = parser.parse_args()
    if args.min_free_mib < 0 or (args.min_free_mib and (args.parallel or args.global_only or not Path("/proc/meminfo").exists())):
        parser.error("use nonnegative --min-free-mib with serialized detailed routing")
    report = json.loads((args.trial / "result.json").read_text())
    top = report["top"]
    if not re.fullmatch(r"\w+", top) or report["measurement"] != "fixed_spef_estimate":
        parser.error("expected SKY130 sizing estimate")
    views = resolve("sky130A", args.root)
    if views["problems"]:
        parser.error(str(views["problems"]))
    ref = Path(views["root"]) / "libs.ref/sky130_fd_sc_hd"
    lib = Path(views["liberty"]["ss_100C_1v60"][0])
    sdc = args.trial / "precision.sdc"
    if not sdc.exists():
        sdc = Path(report["sdc"])
    script = f"""read_lef -tech -library {quoted(ref / "techlef/sky130_fd_sc_hd__nom.tlef")}
read_lef -library {quoted(ref / "lef/sky130_fd_sc_hd.lef")}
read_lef -library {quoted(ref / "lef/sky130_ef_sc_hd.lef")}
read_liberty {quoted(lib)}
read_def {quoted(args.layout)}
if {{[[ord::get_db_block] getName] ne "{top}"}} {{error "design mismatch"}}
read_sdc {quoted(sdc)}
set_propagated_clock [all_clocks]
write_def before.def
remove_fillers
{_tcl_route_snapshot()}
{swaps(report['edits'])}
{_tcl_legalize_local()}
set_routing_layers -signal met1-met5 -clock met1-met5
{_tcl_ripup_changed()}
if {{$eco_changed == 0}} {{error "no nets selected"}}
global_route -congestion_iterations 50
write_guides changes.guide
set_thread_count 2
detailed_route -droute_end_iter 40 -output_drc route.drc -drc_report_iter_step 1
if {{![design_is_routed]}} {{error "unrouted nets"}}
check_antennas -report_file antenna.rpt
write_db routed.odb
write_def routed.def
write_verilog routed.v
puts NEON_REPLAY_DONE
"""
    if args.global_only:
        script = script.split("set_thread_count", 1)[0] + "puts NEON_GLOBAL_DONE\n"
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "replay.tcl").write_text(script)
    with replay_slot(args.out.parent, args.min_free_mib,
                     args.parallel or args.global_only or os.name != "posix"):
        started = time.monotonic()
        with (args.out / "openroad.log").open("w") as log:
            rc = subprocess.call([args.openroad, "-no_init", "-exit", "replay.tcl"],
                                 cwd=args.out, stdout=log, stderr=subprocess.STDOUT)
        (args.out / "process.json").write_text(json.dumps(
            dict(returncode=rc, wall_s=time.monotonic() - started, global_only=args.global_only)))
    lines = (args.out / "openroad.log").read_text(errors="replace").splitlines()
    print("\n".join(lines[-8:]))
    marker = "NEON_GLOBAL_DONE" if args.global_only else "NEON_REPLAY_DONE"
    if rc or marker not in lines:
        return rc or 1
    audit(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
