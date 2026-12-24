"""Replay the pre-GRT SRAM checkpoint with stronger violating drivers."""
import argparse
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--followup", type=Path, action="append", default=[],
                        help="Also repair residual drivers from a reroute of this checkpoint")
    args = parser.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    state = json.loads(next(run.glob("38-*/state_out.json")).read_text())
    original = Path(state["nl"]).read_text()
    swaps = {}
    reports = []
    for source in [run, *args.followup]:
        corners = sorted(source.glob("*-openroad-stapostpnr/*/checks.rpt"))
        if len(corners) != 9:
            raise ValueError(f"Expected nine extracted corners in {source}, found {len(corners)}")
        reports.extend(corners)
    for report in reports:
        section = report.read_text().split("max capacitance")[0]
        for inst in re.findall(r"(?m)^\s*(\w+)/(?:Z|ZN)\s+3\.0+\s+.*\(VIOLATED\)", section):
            match = re.search(rf"\b(gf180mcu_fd_sc_mcu7t5v0__\w+)_1\s+{inst}\s*\(", original)
            if not match:
                raise ValueError(f"Unexpected pre-route driver {inst}")
            swaps[inst] = match[1] + "_2"
    if not swaps:
        raise ValueError("No eligible drivers in post-route reports")
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((run / "resolved.json").read_text())
    lib = config["LIB"]["*_ss_125C_4v50"][0]
    macro, = config["MACROS"].values()
    lines = [f"read_liberty {{{lib}}}", f"read_liberty {{{macro['lib']['*_ss_125C_4v50'][0]}}}",
             f"read_db {{{state['odb']}}}", f"read_sdc {{{state['sdc']}}}"]
    for inst, cell in sorted(swaps.items()):
        lines.append(f"replace_cell {inst} {cell}")
    lines.extend(["detailed_placement", "check_placement -verbose",
                  "write_db sized.odb", "write_def sized.def", "write_verilog sized.nl.v"])
    (out / "resize.tcl").write_text("\n".join(lines) + "\n")
    subprocess.run(["openroad", "-no_init", "-exit", "resize.tcl"], cwd=out, check=True)
    sized = (out / "sized.nl.v").read_text()
    for inst, cell in swaps.items():
        if not re.search(rf"\b{cell}\s+{inst}\s*\(", sized):
            raise ValueError(f"Unverified replacement {inst}")
    for view, suffix in (("odb", "odb"), ("def", "def"), ("nl", "nl.v")):
        state[view] = str(out / f"sized.{suffix}")
    state["pnl"] = None
    (out / "state.json").write_text(json.dumps(state, indent=2))
    (out / "changes.json").write_text(json.dumps(swaps, indent=2))


if __name__ == "__main__":
    main()
