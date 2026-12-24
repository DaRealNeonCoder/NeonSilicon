"""Paired SKY130 TT post-synthesis power for the GPT-OSS two-layer cocotb trace."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

try:
    from tools.neon_clock_gate import run_clock_gating
except ImportError:
    from neon_clock_gate import run_clock_gating


def parse_power(log):
    total = re.search(r"^Total\s+(\S+)\s+(\S+)", log, re.M)
    annotated = re.search(r"^vcd\s+(\d+)", log, re.M)
    missing = re.search(r"^unannotated\s+(\d+)", log, re.M)
    if not total or not annotated or not missing or not int(annotated[1]):
        raise ValueError("Missing OpenSTA power or VCD annotation")
    internal, switching = map(float, total.groups())
    if not all(math.isfinite(v) and v >= 0 for v in (internal, switching)) or not internal + switching:
        raise ValueError("Invalid dynamic power")
    return dict(internal_w=internal, switching_w=switching, dynamic_w=internal + switching,
                annotated_pins=int(annotated[1]), unannotated_pins=int(missing[1]))


def measure(sta, work, trace, report):
    script = work / "measure.tcl"
    script.write_text("""read_liberty $::env(LIB)
read_verilog $::env(MAPPED)
link_design gpt_oss_top
create_clock -period 10 [get_ports clk]
read_vcd -scope gpt_oss_top $::env(VCD)
report_activity_annotation
report_power -digits 8
exit
""")
    result = dict(measurement_kind="post_synth_extracted", top="gpt_oss_top",
                  workload="tb.test_gpt_oss_top.test_multilayer_token_pass",
                  clock_period_ns=10, vcd_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                  liberty=Path(report["liberty"]).name, lec_status=report["lec_status"],
                  icg_cells_inserted=report["icg_cells_inserted"])
    for label, variant in (("baseline", "pre_icg"), ("gated", "icg")):
        net = work / f"gpt_oss_top_{variant}_mapped.v"
        env = dict(os.environ, MAPPED=str(net.resolve()), LIB=report["liberty"],
                   VCD=str(trace.resolve()))
        proc = subprocess.run([sta, "-no_init", "-exit", str(script)], env=env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (work / f"{variant}.log").write_text(proc.stdout)
        if proc.returncode or re.search(r"^Error:", proc.stdout, re.M):
            raise RuntimeError(proc.stdout[-1500:])
        result[label] = parse_power(proc.stdout)
        result[label]["netlist_sha256"] = hashlib.sha256(net.read_bytes()).hexdigest()
    if result["baseline"]["annotated_pins"] != result["gated"]["annotated_pins"]:
        raise ValueError("VCD pin counts differ")
    result["dynamic_reduction_pct"] = 100 * (1 - result["gated"]["dynamic_w"] /
                                             result["baseline"]["dynamic_w"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sta", default="sta")
    parser.add_argument("--liberty", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/evidence/c1/gpt_oss_power.json"))
    args = parser.parse_args()
    if not args.liberty.is_file():
        parser.error("A readable SKY130 TT liberty file is required")
    work = Path("build/c1/gpt_oss_power").resolve()
    work.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path("asic/gpt_oss_top/config.json").read_text())
    rtl = [str((Path("asic/gpt_oss_top") / f.removeprefix("dir::")).resolve())
           for f in cfg["VERILOG_FILES"]]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tb/test_gpt_oss_top.py",
                        "--basetemp", tmp], env=dict(os.environ, WAVES="1", SIM="verilator"),
                       check=True)
        trace, = Path(tmp).rglob("dump.vcd")
        report = run_clock_gating(rtl, cfg["DESIGN_NAME"], liberty=str(args.liberty.resolve()),
                                  out_dir=work, run_lec=False, timeout_s=1200)
        if report.icg_cells_inserted <= 0 or report.post_icg_area_um2 <= 0:
            raise RuntimeError("No mapped ICG design available")
        result = measure(args.sta, work, trace, vars(report))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
