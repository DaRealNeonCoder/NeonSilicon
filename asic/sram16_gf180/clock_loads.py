"""Diagnose GF180D SRAM clock loads without changing any design constraints."""
import argparse
import json
import re
from pathlib import Path


def pin_value(lib, cell, pin, field):
    if not re.search(r"capacitive_load_unit\s*\(\s*1\s*,\s*pf\s*\)", lib, re.I):
        raise ValueError("Expected Liberty capacitances in pF")
    start = re.search(rf'\bcell\s*\(\s*"?{re.escape(cell)}"?\s*\)', lib)
    if not start:
        raise ValueError(f"Missing Liberty cell {cell}")
    body = re.split(r"\bcell\s*\(", lib[start.end():], maxsplit=1)[0]
    section = re.split(rf'\bpin\s*\(\s*"?{pin}"?\s*\)', body, maxsplit=1)[1]
    section = re.split(r"\bpin\s*\(", section, maxsplit=1)[0]
    return float(re.search(rf"\b{field}\s*:\s*([\d.eE+-]+)", section)[1])


def clock_loads(run, netlist):
    cfg = json.loads((run / "resolved.json").read_text())
    macro, = cfg["MACROS"]
    cells = re.findall(r"(?m)^\s*(gf180mcu_\w+)\s+(\w+)\s*\(([^;]+)\);", netlist.read_text())
    drivers, clocks = {}, {}
    for cell, inst, ports in cells:
        pins = dict(re.findall(r"\.(\w+)\((\w+)\)", ports))
        if cell == macro:
            clocks[inst] = pins["CLK"]
        elif "Z" in pins:
            drivers[pins["Z"]] = (cell, inst)
    if set(clocks) != set(cfg["MACROS"][macro]["instances"]):
        raise ValueError("Netlist and configured SRAM instances differ")
    limit = cfg["MAX_CAPACITANCE_CONSTRAINT"]
    result = {"netlist": str(netlist), "flow_limit_pf": limit, "corners": {}}
    for key, path in cfg["MACROS"][macro]["lib"].items():
        lib = Path(path[0]).read_text()
        load = pin_value(lib, macro, "CLK", "capacitance")
        scl = Path(cfg["LIB"][key][0]).read_text()
        caps = {cell: pin_value(scl, cell, "Z", "max_capacitance")
                for cell in {drivers[n][0] for n in clocks.values()}}
        result["corners"][key] = {
            "pin_pf": load, "pin_alone_above_limit": load > limit,
            "driver_limits_pf": caps,
            "banks": {inst: {"net": n, "driver": drivers[n][1], "cell": drivers[n][0]}
                      for inst, n in clocks.items()},
        }
    return result


def check_extracted(result, sta):
    """Cross-reference reported violations only. Do not waive the flow limit."""
    rows = {}
    for report in sorted(sta.glob("*/checks.rpt")):
        name = report.parent.name
        data = result["corners"]["*_" + name.split("_", 1)[1]]
        text = report.read_text()
        if "max capacitance" not in text:
            raise ValueError(f"No capacitance section in {report}")
        section = text.split("max capacitance", 1)[1].strip().split("\n\n", 1)[0]
        pins = {bank["driver"] + "/Z": (inst, bank) for inst, bank in data["banks"].items()}
        if len(pins) != len(data["banks"]):
            raise ValueError("Expected independent clock drivers per bank")
        violations = []
        for line in section.splitlines():
            if "(VIOLATED)" not in line:
                continue
            pin, limit, value, *_ = line.split()
            entry = {"pin": pin, "limit_pf": float(limit), "load_pf": float(value)}
            if pin in pins:
                inst, bank = pins[pin]
                lib_max = data["driver_limits_pf"][bank["cell"]]
                entry.update(bank=inst, liberty_limit_pf=lib_max,
                             liberty_margin_pf=round(lib_max - float(value), 6))
            violations.append(entry)
        rows[name] = violations
    if len(rows) != 9:
        raise ValueError(f"Expected nine extracted corners, found {len(rows)}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("netlist", type=Path)
    parser.add_argument("--sta", type=Path, help="Post-route STA directory with corner reports")
    args = parser.parse_args()
    data = clock_loads(args.run, args.netlist)
    if args.sta:
        data["violations"] = check_extracted(data, args.sta)
    print(json.dumps(data, indent=2))
