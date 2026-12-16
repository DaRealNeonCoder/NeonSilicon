#!/usr/bin/env python3
"""NeonSilicon Interactive Debug Workbench (Phase D4) — offline zero-CDN HTML.

Generates a self-contained ``workbench.html`` + ``workbench_manifest.json``
containing:

* a naja-schematic-inspired hierarchical netlist SVG explorer (lazy expand,
  module drill-down, net highlight, search) built from Yosys JSON or a
  post-route ``*.nl.v`` gate-level netlist;
* a physical layout canvas (die / macro / cell geometry from DEF, floorplan
  ``.flp`` tiles, or an embedded OpenROAD render PNG) with toggleable
  overlays — Critical Path, RUDY Congestion, PDNSim IR-Drop, HotSpot Thermal —
  each carrying an explicit ``measurement_kind`` badge and a color-scale
  legend (Rule of Iron: analytical heatmaps can never be confused with
  extracted OpenROAD/PDNSim maps);
* a 14-gate signoff + coverage summary strip ingesting
  ``signoff_scorecard.json``, ``coverage_summary.json``, ``metrics.json`` and
  ``power_signoff.json`` when supplied.

Every data layer carries one of the five sanctioned ``measurement_kind``
values: ``post_route_extracted``, ``pre_route_estimate``, ``analytical_proxy``,
``ml_surrogate``, ``rtl_coverage``.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html as html_mod
import io
import json
import math
import re
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Measurement kind contract (Rule of Iron).
# ---------------------------------------------------------------------------
MEASUREMENT_KINDS = (
    "post_route_extracted",
    "pre_route_estimate",
    "analytical_proxy",
    "ml_surrogate",
    "rtl_coverage",
)

# Ordered 14-gate commercial signoff checklist (kept intentionally in sync
# with tools/neon_signoff.GATE_SPECS so the workbench stays standalone).
SIGNOFF_GATE_SPECS: tuple[tuple[int, str, str], ...] = (
    (1, "rtl_lint", "RTL Lint"),
    (2, "cdc_rdc", "Static CDC / RDC"),
    (3, "sdc_check_timing", "SDC check_timing"),
    (4, "functional_coverage", "Functional + Coverage Verification"),
    (5, "formal_sby", "Formal Unit Properties (sby)"),
    (6, "post_route_lec", "Post-Route Formal LEC"),
    (7, "mcmm_timing", "Multi-Corner Setup/Hold STA"),
    (8, "drv_signoff", "Electrical DRV Signoff"),
    (9, "si_crosstalk", "SI / Crosstalk"),
    (10, "sdf_gls", "SDF Timing-Annotated GLS"),
    (11, "physical_drc", "Physical DRC"),
    (12, "lvs_antenna", "LVS + Antenna"),
    (13, "pdn_ir_drop", "Power Grid Continuity & IR Drop"),
    (14, "dft_mbist", "DFT / MBIST"),
)
N_SIGNOFF_GATES = len(SIGNOFF_GATE_SPECS)

# Rule of Iron: canonical measurement_kind per layer id. Analytical results
# stay analytical_proxy / ml_surrogate; extracted physical data is
# post_route_extracted; simulation coverage is rtl_coverage.
REQUIRED_KIND_MAP = {
    "critical_path": "post_route_extracted",
    "ir_drop": "post_route_extracted",
    "rudy": "analytical_proxy",
    "thermal": "ml_surrogate",
    "signoff": "post_route_extracted",
    "coverage": "rtl_coverage",
}

_OUTPUT_PINS = ("Z", "QN", "ZN", "Q", "O", "CO", "SUM", "COUT", "Y", "OUT")

# Rendering bounds (lazy, hard-capped): large netlists never freeze the page.
LIMIT_CELLS = 90
LIMIT_NETS = 120
LIMIT_HIER_CHILDREN = 120
LIMIT_DRAW_CELLS = 5200


def validate_measurement_kind(kind: Any) -> str:
    """Return ``kind`` if it is a sanctioned measurement kind, else raise."""
    text = str(kind)
    if text not in MEASUREMENT_KINDS:
        raise ValueError(
            f"invalid measurement_kind {text!r}; expected one of {MEASUREMENT_KINDS}"
        )
    return text


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _esc(text: Any) -> str:
    return html_mod.escape(str(text), quote=True)


def _normalize_net_name(name: str) -> str:
    """Normalize Verilog escaped identifiers (``\\\\a_q[0] `` -> ``a_q[0]``)."""
    text = str(name).strip()
    if text.startswith("\\"):
        text = text[1:].rstrip()
    return text


def _pin_is_output(pin: str) -> bool:
    return pin.upper() in _OUTPUT_PINS


# ---------------------------------------------------------------------------
# Netlist ingestion: Yosys JSON or post-route gate-level Verilog.
# ---------------------------------------------------------------------------
def _is_top_attr(attrs: dict[str, Any]) -> bool:
    flag = attrs.get("top")
    if isinstance(flag, str):
        return flag.lstrip("0") == "1"
    return flag in (1, True)


def parse_yosys_json(data: dict[str, Any], top: str | None = None) -> dict[str, Any]:
    """Build the workbench netlist model from a Yosys ``write_json`` dump.

    Produces per-module ``ports``/``cells``/``nets`` plus a hierarchy list.
    """
    modules_raw = data.get("modules")
    if not isinstance(modules_raw, dict) or not modules_raw:
        raise ValueError("Yosys JSON contains no modules")

    if top is None:
        for name, mod in modules_raw.items():
            if _is_top_attr(mod.get("attributes") or {}):
                top = name
                break
        else:
            top = next(iter(modules_raw))
    if top not in modules_raw:
        raise ValueError(f"top module {top!r} not present in Yosys JSON modules")

    modules: dict[str, Any] = {}
    for mod_name, mod in modules_raw.items():
        attrs = mod.get("attributes") or {}
        ports_raw = mod.get("ports") or {}
        ports = []
        for port_name, port in ports_raw.items():
            bits = port.get("bits") or []
            ports.append(
                {
                    "name": _normalize_net_name(port_name),
                    "dir": port.get("direction", "inout"),
                    "width": max(len(bits), 1),
                }
            )

        bit_to_net: dict[Any, str] = {}
        for net_name, net in (mod.get("netnames") or {}).items():
            display = _normalize_net_name(net_name)
            bits = net.get("bits") or []
            for index, bit in enumerate(bits):
                if len(bits) > 1:
                    bit_to_net.setdefault(bit, f"{display}[{index}]")
                else:
                    bit_to_net.setdefault(bit, display)

        cells = []
        nets: dict[str, dict[str, Any]] = {}
        for cell_name, cell in (mod.get("cells") or {}).items():
            conns: dict[str, str] = {}
            directions = cell.get("port_directions") or {}
            for pin, bits in (cell.get("connections") or {}).items():
                for index, bit in enumerate(bits):
                    net_name = bit_to_net.get(bit, f"$unnamed_{bit}")
                    key = pin if len(bits) == 1 else f"{pin}[{index}]"
                    conns[key] = net_name
                    direction = directions.get(pin)
                    is_out = direction == "output" if direction else _pin_is_output(pin)
                    side = "drivers" if is_out else "loads"
                    nets.setdefault(net_name, {"drivers": [], "loads": []})[side].append(
                        {"inst": _normalize_net_name(cell_name), "pin": pin}
                    )
            cells.append(
                {
                    "name": _normalize_net_name(cell_name),
                    "type": str(cell.get("type", "?")),
                    "connections": conns,
                }
            )
        for port in ports:
            for index, bit in enumerate(ports_raw[port["name"]].get("bits") or []):
                net_name = bit_to_net.get(bit, f"{port['name']}[{index}]")
                side = "drivers" if port["dir"] == "input" else "loads"
                nets.setdefault(net_name, {"drivers": [], "loads": []})[side].append(
                    {"inst": f"<port>:{port['name']}", "pin": port["name"]}
                )

        modules[mod_name] = {
            "ports": ports,
            "cells": cells,
            "nets": nets,
            "blackbox": bool("blackbox" in attrs or not mod.get("cells")),
            "attributes": {k: v for k, v in attrs.items() if k in ("src", "hdlname")},
        }

    top_mod = modules[top]
    hierarchy = [
        {"inst": cell["name"], "module": cell["type"]}
        for cell in top_mod["cells"]
        if cell["type"] in modules
        and cell["type"] != top
        and not modules[cell["type"]]["blackbox"]
        and modules[cell["type"]]["cells"]
    ]
    return {
        "format": "yosys_json",
        "top": top,
        "modules": modules,
        "hierarchy": hierarchy,
        "stats": {
            "modules": len(modules),
            "cells": len(top_mod["cells"]),
            "nets": len(top_mod["nets"]),
        },
    }


_INST_RE = re.compile(r"^(\S+)\s+(\S+)\s*\(\s*$")
_PIN_RE = re.compile(r"^\s*\.([^\s(]+)\(([^()]*)\)[)\s,;]*$")
_SINGLE_INST_RE = re.compile(r"^(\S+)\s+(\S+)\s*\(\s*(.+)\s*\)\s*;\s*$")
_PIN_SPLIT_RE = re.compile(r"\.([^\s(]+)\(([^()]*)\)")


def parse_netlist_verilog(text: str, top: str | None = None) -> dict[str, Any]:
    """Build the workbench netlist model from a gate-level Verilog netlist.

    Handles post-route LibreLane ``*.nl.v`` style: ``celltype inst (.PIN(net),
    ...);`` with escaped identifiers (``\\\\u_mul.m ``).
    """
    modules: dict[str, Any] = {}
    current: dict[str, Any] | None = None

    def _add_connection(cell: dict[str, Any], pin: str, net_name: str) -> None:
        cell["connections"][pin] = net_name
        assert current is not None
        net = current["nets"].setdefault(net_name, {"drivers": [], "loads": []})
        side = "drivers" if _pin_is_output(pin) else "loads"
        net[side].append({"inst": cell["name"], "pin": pin})

    body = re.sub(r"//[^\n]*", "", text)
    body = re.sub(r"\bendmodule\b", "endmodule ;", body)
    for stmt in body.split(";"):
        line = " ".join(stmt.split())
        if not line:
            continue
        module_m = re.match(r"^module\s+(\S+?)(?:\s*\((.*)\))?$", line)
        if module_m:
            current = {
                "ports": [],
                "cells": [],
                "nets": {},
                "blackbox": False,
                "attributes": {},
            }
            modules[_normalize_net_name(module_m.group(1))] = current
            header = module_m.group(2) or ""
            for pdir, gname in re.findall(
                r"\b(input|output|inout)\s+(?:\[\s*\d+\s*:\s*\d+\s*\]\s+)?([\w$.\[\]/\\]+)",
                header,
            ):
                current["ports"].append(
                    {
                        "name": _normalize_net_name(gname.rstrip(",);")),
                        "dir": pdir,
                        "width": 1,
                    }
                )
            continue
        if current is None:
            continue
        if line.startswith("endmodule"):
            current = None
            continue
        port_m = re.match(
            r"^(input|output|inout)\s+(?:wire\s+|reg\s+|logic\s+)?"
            r"(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s+)?(.*)$",
            line,
        )
        if port_m:
            width = 1
            if port_m.group(2) is not None:
                width = abs(int(port_m.group(2)) - int(port_m.group(3))) + 1
            for net_name in port_m.group(4).split(","):
                name = _normalize_net_name(net_name)
                if name:
                    current["ports"].append(
                        {"name": name, "dir": port_m.group(1), "width": width}
                    )
            continue
        if re.match(r"^wire(\s|$)", line):
            continue  # nets are discovered through connections
        inst_head = re.match(r"^(\S+)\s+(\\\S+\s|\S+)\s*\(\s*(.*)$", line)
        if inst_head:
            cell_type = _normalize_net_name(inst_head.group(1))
            cell_name = _normalize_net_name(inst_head.group(2).rstrip(","))
            body_text = inst_head.group(3)
            if cell_type in ("input", "output", "inout", "wire", "assign", "if", "endmodule"):
                continue
            cell = {
                "name": cell_name,
                "type": cell_type,
                "connections": {},
            }
            for pin, net in _PIN_SPLIT_RE.findall(body_text):
                _add_connection(cell, pin, _normalize_net_name(net))
            current["cells"].append(cell)

    if not modules:
        raise ValueError("no module declarations found in netlist")
    if top is None:
        top = next(iter(modules))
    if top not in modules:
        raise ValueError(f"top module {top!r} not present in netlist")
    top_mod = modules[top]
    return {
        "format": "verilog_netlist",
        "top": top,
        "modules": modules,
        "hierarchy": [],
        "stats": {
            "modules": len(modules),
            "cells": len(top_mod["cells"]),
            "nets": len(top_mod["nets"]),
        },
    }


def load_netlist(
    yosys_json: Path | None = None,
    verilog: Path | None = None,
    top: str | None = None,
) -> dict[str, Any]:
    """Load a netlist model from either a Yosys JSON dump or a ``.nl.v`` file."""
    if yosys_json is not None and Path(yosys_json).is_file():
        model = parse_yosys_json(
            json.loads(Path(yosys_json).read_text(encoding="utf-8")), top=top
        )
        model["source"] = str(yosys_json)
        return model
    if verilog is not None and Path(verilog).is_file():
        model = parse_netlist_verilog(Path(verilog).read_text(encoding="utf-8"), top=top)
        model["source"] = str(verilog)
        return model
    raise FileNotFoundError("no netlist source (Yosys JSON or .nl.v) was found")


# ---------------------------------------------------------------------------
# Physical geometry: DEF, floorplan tiles, render PNG.
# ---------------------------------------------------------------------------
def parse_def_geometry(text: str) -> dict[str, Any]:
    """Parse die area, rows and components (cells/macros) from a DEF file.

    Coordinates are converted from DEF units to microns.
    """
    units_match = re.search(r"UNITS DISTANCE MICRONS\s+(\d+)", text)
    units = int(units_match.group(1)) if units_match else 1000
    die_match = re.search(
        r"DIEAREA\s*\(\s*(\S+)\s+(\S+)\s*\)\s*\(\s*(\S+)\s+(\S+)\s*\)", text
    )
    die_area = None
    if die_match:
        x1, y1, x2, y2 = (float(die_match.group(i)) / units for i in range(1, 5))
        die_area = [x1, y1, x2, y2]

    design_match = re.search(r"^DESIGN\s+(\S+)\s*;", text, re.MULTILINE)

    rows: list[dict[str, Any]] = []
    for row_match in re.finditer(
        r"^ROW\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(?:DO\s+(\S+)\s+)"
        r"BY\s+(\S+)\s+(?:STEP\s+(\S+)\s+(\S+)\s*)?;",
        text,
        re.MULTILINE,
    ):
        rows.append(
            {
                "name": row_match.group(1),
                "x_um": float(row_match.group(3)) / units,
                "y_um": float(row_match.group(4)) / units,
                "orient": row_match.group(5),
                "num_x": int(row_match.group(6)),
                "step_x_um": float(row_match.group(8)) / units if row_match.group(8) else 0.0,
                "step_y_um": float(row_match.group(9)) / units if row_match.group(9) else 0.0,
            }
        )

    comp_section = re.search(
        r"^COMPONENTS\s+(\d+)\s*;([\s\S]*?)^END COMPONENTS", text, re.MULTILINE
    )
    cells: list[dict[str, Any]] = []
    if comp_section:
        for comp in re.finditer(
            r"^\s*-\s+(\S+)\s+(\S+)\s*(?:\+\s*SOURCE\s+\S+\s*)?"
            r"(?:\+\s*(PLACED|FIXED|COVER)\s*\(\s*(\S+)\s+(\S+)\s*\)\s*(\S+))?",
            comp_section.group(2),
            re.MULTILINE,
        ):
            status = comp.group(3)
            x = float(comp.group(4)) / units if comp.group(4) else None
            y = float(comp.group(5)) / units if comp.group(5) else None
            cells.append(
                {
                    "name": _normalize_net_name(comp.group(1)),
                    "type": comp.group(2),
                    "status": status or "UNPLACED",
                    "x_um": x,
                    "y_um": y,
                    "orient": comp.group(6) or "N",
                    "is_macro": status == "FIXED",
                }
            )

    return {
        "design": design_match.group(1) if design_match else None,
        "units_per_micron": units,
        "die_area_um": die_area,
        "rows": rows,
        "cells": cells,
    }


def load_floorplan_tiles(path: Path) -> list[dict[str, Any]]:
    """Parse a HotSpot-style ``.flp`` floorplan (MKS meters) to micron tiles."""
    tiles = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            w, h, x, y = (float(p) * 1e6 for p in parts[1:5])
        except ValueError:
            continue
        tiles.append({"name": parts[0], "x_um": x, "y_um": y, "w_um": w, "h_um": h})
    return tiles


def load_render_png_base64(path: Path | None) -> str | None:
    """Embed an OpenROAD/KLayout render PNG as a data URI (no CDN)."""
    if not path or not Path(path).is_file():
        return None
    payload = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


# ---------------------------------------------------------------------------
# Analysis layers: critical path, IR drop, RUDY, HotSpot thermal.
# ---------------------------------------------------------------------------
def parse_critical_path(text: str) -> dict[str, Any] | None:
    """Extract the worst critical path from an OpenSTA/OpenROAD ``max.rpt``."""
    paths: list[dict[str, Any]] = []
    entry: dict[str, Any] | None = None
    for line in text.splitlines():
        start = re.match(r"^Startpoint:\s+(\S+)(?:\s*\((.*)\))?", line)
        if start:
            entry = {
                "startpoint": _normalize_net_name(start.group(1)),
                "endpoint": None,
                "hops": [],
            }
            continue
        end = re.match(r"^Endpoint:\s+(\S+)(?:\s*\((.*)\))?", line)
        if end and entry is not None:
            entry["endpoint"] = _normalize_net_name(end.group(1))
            entry["endpoint_desc"] = end.group(2)
            continue
        stage = re.match(
            r"^\s+(?:[+-]?\d+(?:\.\d+)?\s+){1,5}[\^v]\s+(\S+?)(?:/(\S+))?\s+\((\S+)\)\s*$",
            line,
        )
        if stage and entry is not None:
            entry["hops"].append(
                {
                    "inst": _normalize_net_name(stage.group(1)),
                    "pin": stage.group(2),
                    "cell_type": stage.group(3),
                }
            )
            continue
        slack = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s+slack\s*\((\w+)\)", line)
        if slack and entry is not None:
            entry["slack_ns"] = float(slack.group(1))
            entry["status"] = slack.group(2).upper()
            paths.append(entry)
            entry = None
    if not paths:
        return None
    paths.sort(key=lambda p: (p.get("slack_ns") is None, p.get("slack_ns", 0.0)))
    worst = paths[0]
    return {
        "startpoint": worst["startpoint"],
        "endpoint": worst.get("endpoint"),
        "slack_ns": worst["slack_ns"],
        "status": worst.get("status", "MET"),
        "cells": list(worst.get("hops", [])),
        "n_paths": len(paths),
    }


def parse_irdrop_csv(text: str, supply_v: float | None = None) -> dict[str, Any]:
    """Parse PDNSim per-instance voltage output (CSV) into an IR-drop layer.

    ``Instance,Terminal,Layer,X location,Y location,Voltage`` rows become
    instance-point measurements plus a worst/average drop summary.
    """
    points: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header is None:
        raise ValueError("empty IR-drop CSV")
    for row in reader:
        if len(row) < 6:
            continue
        try:
            x, y, voltage = float(row[3]), float(row[4]), float(row[5])
        except ValueError:
            continue
        points.append({"instance": row[0], "x_um": x, "y_um": y, "voltage_v": voltage})
    if not points:
        raise ValueError("IR-drop CSV contains no measurement rows")
    voltages = [p["voltage_v"] for p in points]
    measured_peak = max(voltages)
    supply_source = "measured_peak"
    # Measurement integrity (Rule of Iron): a parametric `supply_v` from an
    # adjacent artifact may describe a different design/voltage domain (e.g. a
    # 1.8 V sky130 signoff next to a GF180 ~5 V run). Inconsistent supplies can
    # never silently zero the drop map — fall back to the CSV's own measured
    # domain and label which source was trusted.
    if supply_v is None or supply_v < measured_peak:
        supply_v = measured_peak
        supply_source = "measured_peak (supplied supply_v inconsistent or absent)"
    else:
        supply_source = "parametric"
    drops = [max(0.0, supply_v - v) for v in voltages]
    worst_drop = max(drops) if drops else 0.0
    avg_drop = sum(drops) / len(drops) if drops else 0.0
    pct = (worst_drop / supply_v * 100.0) if supply_v else 0.0
    return {
        "points": points,
        "supply_v": supply_v,
        "supply_source": supply_source,
        "measured_peak_v": measured_peak,
        "worst_drop_v": worst_drop,
        "average_drop_v": avg_drop,
        "percentage_drop": pct,
    }


def parse_irdrop_report(text: str) -> dict[str, Any]:
    """Parse the PDNSim ``irdrop.rpt`` summary blocks (per net)."""
    nets = []
    for block in re.finditer(r"Net\s*:\s*(\S+)\s*([\s\S]*?)(?=Net\s*:|\Z)", text):
        body = block.group(2)

        def grab(label: str) -> float | None:
            match = re.search(rf"{label}\s*:\s*([0-9.eE+-]+)", body)
            return float(match.group(1)) if match else None

        nets.append(
            {
                "net": block.group(1),
                "worst_drop_v": grab("Worstcase IR drop"),
                "average_drop_v": grab("Average IR drop"),
                "percentage_drop": grab("Percentage drop"),
            }
        )
    return {"nets": nets}


def build_rudy(
    cells: list[dict[str, Any]],
    nets: dict[str, dict[str, Any]],
    *,
    jit_um: float = 2.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute the RUDY (Rectangular Uniform wire Density Yield) congestion proxy.

    For every multi-pin net, its bounding box over placed member cell centers is
    the routing region; the net's HPWL is spread uniformly over that box and
    accumulated per instance. Purely analytical — never an extracted routing
    map. Returns per-cell ``rudy`` values and layer metadata.
    """
    positioned = {
        c["name"]: c
        for c in cells
        if _to_float(c.get("x_um")) is not None and _to_float(c.get("y_um")) is not None
    }
    demand: dict[str, float] = {}
    nets_considered = 0
    max_rudy = 0.0
    for net in nets.values():
        members = {f["inst"] for f in net.get("drivers", [])} | {
            f["inst"] for f in net.get("loads", [])
        }
        points = [
            (positioned[m]["x_um"], positioned[m]["y_um"])
            for m in sorted(members)
            if m in positioned
        ]
        if len(points) < 2:
            continue
        nets_considered += 1
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        w = max(xs) - min(xs) + jit_um
        h = max(ys) - min(ys) + jit_um
        hpwl = w + h
        density = hpwl / max(w * h, 1e-9)
        for m in members:
            if m in positioned:
                demand[m] = demand.get(m, 0.0) + density
    rudy_cells = []
    for name, value in sorted(demand.items()):
        max_rudy = max(max_rudy, value)
        rudy_cells.append({"instance": name, "rudy": value})
    return rudy_cells, {
        "max_rudy": max_rudy,
        "nets_considered": nets_considered,
        "instances_scored": len(rudy_cells),
    }


def build_critical_path_layer(
    critical_path: dict[str, Any] | None, cells: list[dict[str, Any]]
) -> dict[str, Any]:
    """Attach decoded geometry to critical-path hops for the layout overlay."""
    positioned = {c["name"]: c for c in cells}
    points = []
    for hop in (critical_path or {}).get("cells", []):
        cell = positioned.get(hop["inst"])
        if cell and _to_float(cell.get("x_um")) is not None:
            points.append(
                {
                    "instance": cell["name"],
                    "type": cell.get("type", hop.get("cell_type")),
                    "pin": hop.get("pin"),
                    "x_um": cell["x_um"],
                    "y_um": cell["y_um"],
                }
            )
    return {"points": points, "summary": critical_path}


def extract_thermal_grid(power_signoff: dict[str, Any]) -> dict[str, Any] | None:
    """Pull the HotSpot closed-loop temperature grid from a power-signoff JSON.

    HotSpot-style 2D-RC closed-loop grids are surrogate/analytical models, so
    the layer defaults to ``ml_surrogate`` and is relabeled only when the
    artifact itself claims a sanctioned extraction kind.
    """
    thermal = power_signoff.get("thermal") if isinstance(power_signoff, dict) else None
    if not isinstance(thermal, dict):
        return None
    grid = thermal.get("temp_grid_c")
    if not isinstance(grid, list) or not grid or not isinstance(grid[0], list):
        return None
    # Rule of Iron: a closed-loop HotSpot 2D-RC model is a surrogate. It only
    # upgrades to a stricter kind when the *thermal subtree itself* declares a
    # sanctioned extraction kind — never because the surrounding document's
    # top-level measurement_kind claims post_route_extracted.
    declared = thermal.get("measurement_kind") or thermal.get("result_kind")
    kind = (
        declared
        if declared in ("post_route_extracted", "ml_surrogate")
        else "ml_surrogate"
    )
    return {
        "rows": len(grid),
        "cols": len(grid[0]),
        "temp_grid_c": grid,
        "ambient_c": _to_float(thermal.get("ambient_c")),
        "peak_temp_c": _to_float(thermal.get("peak_temp_c") or thermal.get("max_tj_c")),
        "max_tj_c": _to_float(thermal.get("max_tj_c")),
        "model_kind": thermal.get("thermal_model_kind", "hotspot"),
        "measurement_kind": kind,
    }


# ---------------------------------------------------------------------------
# Signoff + coverage strip ingestion.
# ---------------------------------------------------------------------------
def build_signoff_strip(
    scorecard: dict[str, Any] | None,
    metrics: dict[str, Any] | None,
    power_signoff: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the fixed 14-gate signoff strip structure.

    Gates without evidence render ``MISSING`` — never silently passed.
    """
    by_id: dict[str, dict[str, Any]] = {}
    source = "missing"
    if isinstance(scorecard, dict):
        raw_gates = scorecard.get("gates")
        if isinstance(raw_gates, list):
            for gate in raw_gates:
                if isinstance(gate, dict) and gate.get("id"):
                    by_id[str(gate["id"])] = gate
            source = "signoff_scorecard.json"

    gates = []
    for number, gate_id, name in SIGNOFF_GATE_SPECS:
        gate = by_id.get(gate_id, {})
        status = str(gate.get("status", "MISSING")).upper()
        if status not in ("PASS", "FAIL", "SKIPPED", "MISSING"):
            status = "MISSING"
        kind = gate.get("measurement_kind")
        if kind not in MEASUREMENT_KINDS:
            kind = "post_route_extracted" if gate_id in by_id else None
        gates.append(
            {
                "number": number,
                "id": gate_id,
                "name": gate.get("name", name),
                "status": status,
                "reason": gate.get("reason", ""),
                "measurement_kind": kind,
            }
        )

    counts = {"PASS": 0, "FAIL": 0, "SKIPPED": 0, "MISSING": 0}
    for gate in gates:
        counts[gate["status"]] += 1

    def derive_overall() -> str:
        if counts["FAIL"] > 0:
            return "FAIL"
        if counts["MISSING"] == 0 and counts["PASS"] > 0:
            return "PASS"
        return "INCOMPLETE"

    summary: dict[str, Any]
    if isinstance(scorecard, dict) and isinstance(scorecard.get("summary"), dict):
        raw = scorecard["summary"]
        summary = {
            "overall": raw.get("overall") or derive_overall(),
            "pass": int(raw.get("pass", counts["PASS"]) or 0),
            "fail": int(raw.get("fail", counts["FAIL"]) or 0),
            "skipped": int(raw.get("skipped", counts["SKIPPED"]) or 0),
            "missing": int(raw.get("missing", counts["MISSING"]) or 0),
        }
    else:
        summary = {
            "overall": derive_overall(),
            "pass": counts["PASS"],
            "fail": counts["FAIL"],
            "skipped": counts["SKIPPED"],
            "missing": counts["MISSING"],
        }
    summary["total_gates"] = N_SIGNOFF_GATES

    metric_spotlight: dict[str, Any] = {}
    if isinstance(metrics, dict):
        metric_spotlight = {
            "instance_count": metrics.get("design__instance__count"),
            "instance_area_um2": metrics.get("design__instance__area"),
            "setup_wns_ns": metrics.get(
                "timing__setup__ws__corner:nom_tt_025C_5v00",
                metrics.get("timing__setup__wns"),
            ),
            "hold_wns_ns": metrics.get(
                "timing__hold__ws__corner:nom_tt_025C_5v00",
                metrics.get("timing__hold__wns"),
            ),
            "power_total_w": metrics.get("power__total"),
            "drc_violations": metrics.get("route__drc_errors"),
            "lvs_errors": metrics.get("design__lvs_error__count"),
        }
    power_spotlight: dict[str, Any] = {}
    if isinstance(power_signoff, dict):
        power_spotlight = {
            "overall_status": power_signoff.get("overall_status"),
            "ir_drop_worst_v": (power_signoff.get("pdnsim") or {}).get(
                "worstcase_ir_drop_v"
            ),
            "ir_drop_pct": (power_signoff.get("pdnsim") or {}).get("percentage_drop"),
            "thermal_peak_c": (power_signoff.get("thermal") or {}).get("peak_temp_c"),
            "measurement_kind": power_signoff.get("measurement_kind"),
        }
    return {
        "source": source,
        "gates": gates,
        "summary": summary,
        "metrics_spotlight": metric_spotlight,
        "power_spotlight": power_spotlight,
    }


def build_coverage_strip(coverage: dict[str, Any] | None) -> dict[str, Any]:
    """Wrap ``coverage_summary.json`` for the strip.

    The kind must be ``rtl_coverage`` — a summary carrying any other
    measurement kind is rejected, never relabeled silently.
    """
    if not isinstance(coverage, dict):
        return {"available": False, "measurement_kind": None, "totals": {}}
    kind = coverage.get("measurement_kind", "rtl_coverage")
    if kind != "rtl_coverage":
        raise ValueError(
            f"coverage summary measurement_kind must be 'rtl_coverage', got {kind!r}"
        )
    return {
        "available": True,
        "measurement_kind": "rtl_coverage",
        "totals": coverage.get("totals", {}),
        "gates": coverage.get("gates", {}),
        "inputs": coverage.get("inputs", []),
    }


# ---------------------------------------------------------------------------
# Workbench assembly (netlist + layout + layers + strip).
# ---------------------------------------------------------------------------
def _layer(
    entry_id: str,
    label: str,
    kind: str,
    measurement: dict[str, Any],
    legend: dict[str, Any],
    *,
    default_on: bool = False,
) -> dict[str, Any]:
    validate_measurement_kind(kind)
    return {
        "id": entry_id,
        "label": label,
        "measurement_kind": kind,
        "default_on": default_on,
        "legend": legend,
        "data": measurement,
    }


def load_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not Path(path).is_file():
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def build_workbench(
    *,
    design: str = "design",
    yosys_json: Path | None = None,
    verilog: Path | None = None,
    netlist_top: str | None = None,
    def_path: Path | None = None,
    floorplan_path: Path | None = None,
    render_png: Path | None = None,
    sta_report: Path | None = None,
    irdrop_csv: Path | None = None,
    irdrop_rpt: Path | None = None,
    power_signoff: Path | None = None,
    scorecard: Path | None = None,
    metrics: Path | None = None,
    coverage: Path | None = None,
) -> dict[str, Any]:
    """Assemble every data layer for the offline workbench.

    Layers whose evidence is absent are omitted rather than fabricated, and
    every emitted layer carries an explicit ``measurement_kind`` (Rule of Iron).
    """
    netlist = None
    if (yosys_json is not None and Path(yosys_json).is_file()) or (
        verilog is not None and Path(verilog).is_file()
    ):
        netlist = load_netlist(
            yosys_json=Path(yosys_json) if yosys_json else None,
            verilog=Path(verilog) if verilog else None,
            top=netlist_top,
        )

    layout: dict[str, Any] = {
        "cells": [],
        "rows": [],
        "die_area_um": None,
        "tiles": [],
        "render_png": None,
    }
    if def_path is not None and Path(def_path).is_file():
        parsed = parse_def_geometry(
            Path(def_path).read_text(encoding="utf-8", errors="replace")
        )
        layout["cells"] = parsed["cells"]
        layout["rows"] = parsed["rows"]
        layout["die_area_um"] = parsed["die_area_um"]
        layout["source"] = str(def_path)
    if floorplan_path is not None and Path(floorplan_path).is_file():
        layout["tiles"] = load_floorplan_tiles(Path(floorplan_path))
    if render_png is not None:
        layout["render_png"] = load_render_png_base64(Path(render_png))

    if layout["die_area_um"] is None and layout["cells"]:
        xs = [c["x_um"] for c in layout["cells"] if c["x_um"] is not None]
        ys = [c["y_um"] for c in layout["cells"] if c["y_um"] is not None]
        if xs and ys:
            layout["die_area_um"] = [min(xs), min(ys), max(xs), max(ys)]

    cells = layout["cells"]
    nets = netlist["modules"][netlist["top"]]["nets"] if netlist else {}
    layers: dict[str, Any] = {}

    critical_path = None
    if sta_report is not None and Path(sta_report).is_file():
        critical_path = parse_critical_path(
            Path(sta_report).read_text(encoding="utf-8", errors="replace")
        )
    if critical_path is not None:
        cp_layer = build_critical_path_layer(critical_path, cells)
        layers["critical_path"] = _layer(
            "critical_path",
            "Critical Path",
            "post_route_extracted",
            cp_layer,
            {
                "type": "path",
                "colors": ["#7ee787", "#f5b942", "#ff7b72"],
                "scale_label": "slack (ns): MET -> VIOLATED",
                "min": critical_path.get("slack_ns"),
                "max": 0.0,
            },
            default_on=True,
        )

    if cells and nets:
        rudy_cells, rudy_meta = build_rudy(cells, nets)
        if rudy_cells:
            layers["rudy"] = _layer(
                "rudy",
                "RUDY Congestion",
                "analytical_proxy",
                {"cells": rudy_cells, **rudy_meta},
                {
                    "type": "heatmap",
                    "colors": ["#123629", "#f5b942", "#ff7b72"],
                    "scale_label": "RUDY density (a.u.)",
                    "min": 0.0,
                    "max": rudy_meta["max_rudy"],
                },
            )

    ps_json = load_json_if_exists(Path(power_signoff)) if power_signoff else None
    supply = None
    if isinstance(ps_json, dict):
        supply = _to_float(
            (ps_json.get("pdnsim") or {}).get("supply_voltage_v")
            or (ps_json.get("opensta_power") or {}).get("supply_voltage_v")
        )
    if irdrop_csv is not None and Path(irdrop_csv).is_file():
        ir = parse_irdrop_csv(Path(irdrop_csv).read_text(encoding="utf-8"), supply_v=supply)
        if irdrop_rpt is not None and Path(irdrop_rpt).is_file():
            ir["report_nets"] = parse_irdrop_report(
                Path(irdrop_rpt).read_text(encoding="utf-8", errors="replace")
            )["nets"]
        layers["ir_drop"] = _layer(
            "ir_drop",
            "PDNSim IR-Drop",
            "post_route_extracted",
            ir,
            {
                "type": "points",
                "colors": ["#7ee787", "#f5b942", "#ff7b72"],
                "scale_label": "IR drop (V): low -> worst",
                "min": 0.0,
                "max": ir["worst_drop_v"],
                "supply_v": ir["supply_v"],
                "pct_drop": ir["percentage_drop"],
            },
            default_on=True,
        )

    thermal = extract_thermal_grid(ps_json or {})
    if thermal is not None:
        layers["thermal"] = _layer(
            "thermal",
            "HotSpot Thermal",
            thermal["measurement_kind"],
            thermal,
            {
                "type": "grid",
                "colors": ["#243342", "#f5b942", "#ff7b72"],
                "scale_label": "temperature (degC)",
                "min": thermal.get("ambient_c"),
                "max": thermal.get("peak_temp_c"),
            },
        )

    signoff_source = load_json_if_exists(Path(scorecard)) if scorecard else None
    metrics_json = load_json_if_exists(Path(metrics)) if metrics else None
    coverage_json = load_json_if_exists(Path(coverage)) if coverage else None

    signoff = build_signoff_strip(signoff_source, metrics_json, ps_json)
    coverage_data = build_coverage_strip(coverage_json)

    return {
        "design": design,
        "measurement_kinds": list(MEASUREMENT_KINDS),
        "netlist": netlist,
        "layout": layout,
        "layers": layers,
        "signoff": signoff,
        "coverage": coverage_data,
        "sources": {
            "yosys_json": str(yosys_json) if yosys_json else None,
            "verilog": str(verilog) if verilog else None,
            "def": str(def_path) if def_path else None,
            "sta_report": str(sta_report) if sta_report else None,
            "irdrop_csv": str(irdrop_csv) if irdrop_csv else None,
            "irdrop_rpt": str(irdrop_rpt) if irdrop_rpt else None,
            "power_signoff": str(power_signoff) if power_signoff else None,
            "signoff_scorecard": str(scorecard) if scorecard else None,
            "metrics": str(metrics) if metrics else None,
            "coverage": str(coverage) if coverage else None,
        },
    }


def build_workbench_manifest(data: dict[str, Any]) -> dict[str, Any]:
    """Manifest: explicit measurement_kind per layer (Rule of Iron artifact)."""
    layer_entries: dict[str, Any] = {}
    for layer_id, layer in (data.get("layers") or {}).items():
        layer_entries[layer_id] = {
            "label": layer["label"],
            "measurement_kind": layer["measurement_kind"],
            "expected_kind": REQUIRED_KIND_MAP.get(layer_id),
        }
    layer_entries["signoff"] = {
        "label": "14-Gate Signoff",
        "measurement_kind": "post_route_extracted",
        "expected_kind": REQUIRED_KIND_MAP["signoff"],
    }
    layer_entries["coverage"] = {
        "label": "Coverage",
        "measurement_kind": "rtl_coverage",
        "expected_kind": REQUIRED_KIND_MAP["coverage"],
    }
    return {
        "tool": "neon_workbench",
        "design": data.get("design"),
        "measurement_kinds": list(MEASUREMENT_KINDS),
        "layers": layer_entries,
        "files": ["workbench.html", "workbench_manifest.json"],
    }


# ---------------------------------------------------------------------------
# HTML rendering: offline, zero-CDN, self-contained.
# ---------------------------------------------------------------------------
_CSS = """
:root {
  --bg: #0b1117; --panel: #121b24; --panel-alt: #16222e; --edge: #243342;
  --ink: #e6edf3; --muted: #8b9bb0; --mint: #56f0b8; --ok-bg: #123629; --ok-fg: #56f0b8;
  --bad-bg: #3d161b; --bad-fg: #ff7b72; --warn-bg: #3a2b10; --warn-fg: #f5b942;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, sans-serif; font-variant-numeric: tabular-nums; }
header { background: #070b10; border-bottom: 1px solid var(--edge); }
.wrap { width: min(1280px, 96%); margin: 0 auto; }
header .wrap { display: flex; justify-content: space-between; align-items: center;
  padding: 16px 0; gap: 12px; flex-wrap: wrap; }
.brand { font-size: 20px; font-weight: 700; letter-spacing: -0.4px; }
.brand span { color: var(--mint); }
.kicker { font: 600 11px/1.4 ui-monospace, monospace; text-transform: uppercase;
  letter-spacing: 1px; color: var(--muted); }
main { padding: 22px 0 42px; display: grid; gap: 18px; }
section.card { background: var(--panel); border: 1px solid var(--edge);
  border-radius: 12px; padding: 20px; }
h2 { margin: 0 0 14px; font-size: 16px; letter-spacing: -0.2px; }
h3 { margin: 14px 0 8px; font-size: 12px; color: var(--muted); text-transform: uppercase;
  letter-spacing: 0.7px; font-family: ui-monospace, monospace; }
.row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
.grow { flex: 1; min-width: 0; }
.badge { display: inline-block; padding: 2px 7px; border-radius: 999px;
  font: 700 10px/1.4 ui-monospace, monospace; letter-spacing: 0.5px;
  vertical-align: middle; }
.badge.ok { background: var(--ok-bg); color: var(--ok-fg); }
.badge.bad { background: var(--bad-bg); color: var(--bad-fg); }
.badge.warn { background: var(--warn-bg); color: var(--warn-fg); }
.badge.muted { background: #1c2834; color: var(--muted); }
.kind-badge { background: #16283c; color: #79c0ff; border: 1px solid #234a72; }
.kind-badge.post_route_extracted { background: var(--ok-bg); color: var(--ok-fg);
  border-color: #1c5a3f; }
.kind-badge.analytical_proxy { background: var(--warn-bg); color: var(--warn-fg);
  border-color: #5a4010; }
.kind-badge.ml_surrogate { background: #2c1b3d; color: #bc8cff; border-color: #4a2a68; }
.kind-badge.pre_route_estimate { background: #192d47; color: #79c0ff; border-color: #234a72; }
.kind-badge.rtl_coverage { background: #1c2834; color: var(--mint); border-color: #2b4457; }
.tree { font: 12px/1.8 ui-monospace, monospace; max-height: 380px; overflow: auto;
  border: 1px solid var(--edge); border-radius: 8px; padding: 10px; }
.tree ul { list-style: none; padding-left: 18px; margin: 2px 0; }
.tree li { white-space: nowrap; }
.tree .node-cell, .tree .node-net { cursor: pointer; }
.tree .node-cell:hover, .tree .node-net:hover { color: var(--mint); }
.tree .sel { background: #16324c; border-radius: 4px; }
.tree details > summary { cursor: pointer; color: var(--mint); }
.muted { color: var(--muted); font-size: 12px; }
code { font: 12px/1.4 ui-monospace, monospace; color: var(--mint);
  overflow-wrap: anywhere; }
#schematic svg { width: 100%; height: auto; background: var(--panel-alt);
  border: 1px solid var(--edge); border-radius: 8px; }
#schematic text { font: 10px ui-monospace, monospace; fill: var(--muted); }
#schematic .box { fill: #16222e; stroke: #2f4457; }
#schematic .box-sel { stroke: var(--mint); stroke-width: 2; }
#schematic .wire { stroke: #3a5064; stroke-width: 1.4; fill: none; }
#schematic .wire-hl { stroke: var(--mint); stroke-width: 2.2; }
#schematic circle { fill: var(--mint); }
#layout-canvas { width: 100%; height: 460px; background: var(--panel-alt);
  border: 1px solid var(--edge); border-radius: 8px; }
.overlay-bar { display: flex; gap: 10px; flex-wrap: wrap; margin: 12px 0;
  align-items: center; }
.toggle { display: flex; align-items: center; gap: 8px; background: var(--panel-alt);
  border: 1px solid var(--edge); border-radius: 10px; padding: 8px 12px;
  cursor: pointer; font-size: 12px; }
.toggle input { accent-color: var(--mint); }
.legend { display: flex; align-items: center; gap: 8px; font-size: 11px;
  color: var(--muted); }
.legend .bar { width: 140px; height: 10px; border-radius: 5px; }
.stat-grid { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 10px; }
.stat-grid .stat { background: var(--panel-alt); border: 1px solid var(--edge);
  border-radius: 10px; padding: 10px; text-align: center; }
.stat-grid .stat .label { display: block; font: 600 10px/1.3 ui-monospace, monospace;
  text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); }
.stat-grid .stat strong { display: block; font-size: 18px; margin: 4px 0 2px; }
.gate-strip { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 10px; }
.gate { background: var(--panel-alt); border: 1px solid var(--edge); border-radius: 10px;
  padding: 10px 12px; }
.gate .num { color: var(--muted); font: 700 10px ui-monospace, monospace; }
.gate .name { display: block; font-size: 12px; margin: 3px 0; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.topology { display: flex; gap: 8px; flex-wrap: wrap; }
.topology .module-chip { background: var(--panel-alt); border: 1px solid var(--edge);
  border-radius: 8px; padding: 6px 10px; cursor: pointer; font: 12px ui-monospace, monospace;
  color: var(--ink); }
.topology .module-chip:hover { border-color: var(--mint); color: var(--mint); }
.search-input { background: var(--panel-alt); border: 1px solid var(--edge);
  border-radius: 8px; color: var(--ink); padding: 8px 10px;
  font: 12px ui-monospace, monospace; min-width: 220px; }
button.detail { background: var(--ok-bg); color: var(--ok-fg); border: 1px solid #1c5a3f;
  border-radius: 8px; padding: 5px 10px; font: 600 11px ui-monospace, monospace;
  cursor: pointer; }
@media (max-width: 900px) {
  .stat-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .grid-2 { grid-template-columns: 1fr; }
}
"""

_JS = r"""
(function () {
  const DATA = JSON.parse(document.getElementById('workbench-data').textContent);
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const LIMIT_CELLS = __LIMIT_CELLS__;
  const LIMIT_NETS = __LIMIT_NETS__;
  const LIMIT_HIER = __LIMIT_HIER_CHILDREN__;
  const LIMIT_DRAW = __LIMIT_DRAW_CELLS__;

  /* ---------------- tiny zero-CDN DOM/SVG helpers ---------------- */
  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (key) {
      if (key === 'class') node.className = attrs[key];
      else if (key.indexOf('on') === 0) node.addEventListener(key.slice(2), attrs[key]);
      else node.setAttribute(key, attrs[key]);
    });
    (children || []).forEach(function (child) {
      node.appendChild(typeof child === 'string'
        ? document.createTextNode(child) : child);
    });
    return node;
  }
  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs || {}).forEach(function (key) { node.setAttribute(key, attrs[key]); });
    return node;
  }
  function kindBadge(kind) {
    return el('span', { class: 'badge kind-badge ' + (kind || 'none') },
      [kind || 'unknown']);
  }
  function hexToRgb(hex) {
    const h = hex.replace('#', '');
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16),
            parseInt(h.slice(4, 6), 16)];
  }
  function colorizeValue(t, colors) {
    const v = Math.min(1, Math.max(0, t));
    const segs = colors.length - 1;
    const idx = Math.min(segs - 1, Math.floor(v * segs));
    const k = v * segs - idx;
    const c1 = hexToRgb(colors[idx]), c2 = hexToRgb(colors[idx + 1]);
    return 'rgb(' + c1.map(function (x, i) {
      return Math.round(x + (c2[i] - x) * k);
    }).join(',') + ')';
  }
  function colorRamp(colors) {
    return 'linear-gradient(90deg,' + colors.map(function (c, i) {
      return c + ' ' + (100 * i / (colors.length - 1)).toFixed(1) + '%';
    }).join(',') + ')';
  }

  /* ------------- netlist: lazy tree, drill-down, net highlight ---------- */
  const netState = { module: null, query: '', selectedCell: null, selectedNet: null };
  if (DATA.netlist) netState.module = DATA.netlist.top;

  function modOf(name) { return DATA.netlist && DATA.netlist.modules[name]; }

  function drawSchematic() {
    const holder = document.getElementById('schematic');
    holder.textContent = '';
    const mod = modOf(netState.module);
    if (!mod) {
      holder.appendChild(el('p', { class: 'muted' },
        ['No netlist model (supply --yosys-json or --verilog).']));
      return;
    }
    const q = netState.query.toLowerCase();
    const match = function (s) { return !q || s.toLowerCase().indexOf(q) >= 0; };
    const cells = mod.cells.filter(function (c) {
      return match(c.name) || match(c.type);
    });
    const shown = cells.slice(0, LIMIT_CELLS);
    const rowH = 24, W = 760;
    const H = Math.max(120, 46 + shown.length * rowH);
    const svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H });
    const rowIndex = {};
    shown.forEach(function (c, i) { rowIndex[c.name] = 36 + i * rowH; });
    const boxX = W / 2 - 110, boxW = 220, boxH = 18;

    /* focused nets -> one highlighted wire channel per net */
    const focusNets = [];
    if (netState.selectedNet) focusNets.push(netState.selectedNet);
    if (netState.selectedCell) {
      const sel = mod.cells.filter(function (c) {
        return c.name === netState.selectedCell;
      })[0];
      if (sel) Object.keys(sel.connections).forEach(function (p) {
        const n = sel.connections[p];
        if (focusNets.indexOf(n) < 0 && focusNets.length < 8) focusNets.push(n);
      });
    }
    focusNets.forEach(function (netName, netIdx) {
      const members = [];
      shown.forEach(function (c) {
        Object.keys(c.connections).forEach(function (pin) {
          if (c.connections[pin] === netName) members.push({ inst: c.name, pin: pin });
        });
      });
      if (!members.length) return;
      const channelX = W - 40 - netIdx * 16;
      members.forEach(function (m) {
        const y = rowIndex[m.inst];
        svg.appendChild(svgEl('path', {
          class: 'wire wire-hl',
          d: 'M' + (boxX + boxW) + ',' + y + ' H' + channelX,
        }));
        svg.appendChild(svgEl('circle', { cx: boxX + boxW, cy: y, r: 3 }));
      });
      if (members.length > 1) {
        const ys = members.map(function (m) { return rowIndex[m.inst]; });
        svg.appendChild(svgEl('path', {
          class: 'wire wire-hl',
          d: 'M' + channelX + ',' + Math.min.apply(null, ys) +
             ' V' + Math.max.apply(null, ys),
        }));
        const label = svgEl('text', {
          x: channelX - 4, y: Math.min.apply(null, ys) - 8,
        });
        label.textContent = netName;
        svg.appendChild(label);
      }
    });

    shown.forEach(function (c) {
      const y = rowIndex[c.name] - 9;
      const g = svgEl('g', {});
      g.appendChild(svgEl('rect', {
        x: boxX, y: y, width: boxW, height: boxH, rx: 4,
        class: c.name === netState.selectedCell ? 'box box-sel' : 'box',
      }));
      const label = svgEl('text', { x: boxX + 8, y: y + 13 });
      label.textContent = c.name + ' \u00b7 ' + c.type.split('_').slice(-2).join('_');
      g.appendChild(label);
      g.addEventListener('click', function () {
        netState.selectedCell = c.name;
        netState.selectedNet = null;
        renderAll();
      });
      svg.appendChild(g);
      Object.keys(c.connections).forEach(function (pin) {
        const isOut = /(?:^|_)(?:Z|ZN|Q|QN|O|CO|SUM|COUT|Y|OUT)$/.test(pin);
        svg.appendChild(svgEl('circle', {
          cx: isOut ? boxX + boxW : boxX, cy: rowIndex[c.name], r: 2.4,
        }));
      });
    });

    if (!shown.length) {
      const t = svgEl('text', { x: 14, y: 30 });
      t.textContent = 'No cells match "' + netState.query + '"';
      svg.appendChild(t);
    }
    holder.appendChild(svg);
    holder.appendChild(el('div', { class: 'muted' }, [
      'Module ' + netState.module + ': ' + mod.cells.length + ' cells / ' +
      Object.keys(mod.nets).length + ' nets (drawn: ' + shown.length + ').' +
      (cells.length > LIMIT_CELLS
        ? ' Lazy limit ' + LIMIT_CELLS + ' reached \u2014 refine search to see more.'
        : ''),
    ]));
    if (netState.selectedCell) {
      const sel = mod.cells.filter(function (c) {
        return c.name === netState.selectedCell;
      })[0];
      if (sel) {
        const row = el('div', { class: 'row', style: 'margin-top:8px' });
        row.appendChild(el('code', {}, [sel.name + ' @ ' + sel.type]));
        if (DATA.netlist.modules[sel.type]) {
          row.appendChild(el('button', {
            class: 'detail',
            onclick: function () {
              netState.module = sel.type;
              netState.selectedCell = null;
              netState.selectedNet = null;
              renderAll();
            },
          }, ['Drill into ' + sel.type + ' \u25b8']));
        }
        holder.appendChild(row);
      }
    }
    if (netState.selectedNet) {
      const net = (mod.nets || {})[netState.selectedNet];
      if (net) {
        holder.appendChild(el('div', { class: 'row', style: 'margin-top:8px' }, [
          el('span', { class: 'muted' }, ['Net ' + netState.selectedNet + ': ']),
          el('code', {}, ['drivers = ' + (net.drivers.map(function (d) {
            return d.inst + '.' + d.pin;
          }).join(', ') || '(none)')]),
          el('code', {}, [' loads = ' + (net.loads.map(function (d) {
            return d.inst + '.' + d.pin;
          }).join(', ') || '(none)')]),
        ]));
      }
    }
  }

  function renderTree() {
    const holder = document.getElementById('netlist-tree');
    holder.textContent = '';
    if (!DATA.netlist) {
      holder.appendChild(el('p', { class: 'muted' },
        ['No netlist supplied \u2014 hierarchy explorer inactive.']));
      return;
    }
    const mod = modOf(netState.module);
    const root = el('div', { class: 'tree' });
    root.appendChild(el('div', { class: 'muted' }, [
      'hierarchy \u25b8 ' + netState.module + ' (' + mod.cells.length + ' inst / ' +
      Object.keys(mod.nets).length + ' nets)']));

    /* lazy-expand hierarchy: children hydrate on first <details> open */
    const childDetails = function (parentName) {
      const parent = modOf(parentName);
      const children = (parent.cells || []).filter(function (c) {
        return DATA.netlist.modules[c.type] && DATA.netlist.modules[c.type].cells &&
          !DATA.netlist.modules[c.type].blackbox;
      });
      const det = el('details', {});
      det.appendChild(el('summary', {}, [
        parentName + ' \u00b7 ' + children.length + ' child instances']));
      det.addEventListener('toggle', function () {
        if (!det.open || det.dataset.loaded) return;
        det.dataset.loaded = '1';
        const ul = el('ul', {});
        children.slice(0, LIMIT_HIER).forEach(function (c) {
          const li = el('li', {});
          const hdr = el('span', { class: 'node-cell' },
            [c.name + ' \u2192 ' + c.type + ' ']);
          hdr.addEventListener('click', function (ev) {
            ev.preventDefault();
            ev.stopPropagation();
            netState.module = c.type;
            netState.selectedCell = null;
            netState.selectedNet = null;
            renderAll();
          });
          li.appendChild(hdr);
          li.appendChild(childDetails(c.type));
          ul.appendChild(li);
        });
        if (children.length > LIMIT_HIER)
          ul.appendChild(el('li', { class: 'muted' },
            ['+' + (children.length - LIMIT_HIER) + ' more (lazy limit)']));
        det.appendChild(ul);
      });
      return det;
    };
    root.appendChild(childDetails(netState.module));

    root.appendChild(el('h3', {}, ['Nets (click to highlight)']));
    const q = netState.query.toLowerCase();
    const netUl = el('ul', {});
    const netNames = Object.keys(mod.nets).filter(function (n) {
      return !q || n.toLowerCase().indexOf(q) >= 0;
    });
    netNames.slice(0, LIMIT_NETS).forEach(function (n) {
      const li = el('li', { class: 'node-net' }, [n]);
      if (n === netState.selectedNet) li.className = 'node-net sel';
      li.addEventListener('click', function () {
        netState.selectedNet = n;
        netState.selectedCell = null;
        renderAll();
      });
      netUl.appendChild(li);
    });
    if (netNames.length > LIMIT_NETS)
      netUl.appendChild(el('li', { class: 'muted' },
        ['+' + (netNames.length - LIMIT_NETS) + ' more (lazy limit ' + LIMIT_NETS + ')']));
    root.appendChild(netUl);

    root.appendChild(el('h3', {}, ['Cells (click to select)']));
    const cellUl = el('ul', {});
    const cells = (mod.cells || []).filter(function (c) {
      return !q || c.name.toLowerCase().indexOf(q) >= 0 ||
        c.type.toLowerCase().indexOf(q) >= 0;
    });
    cells.slice(0, LIMIT_CELLS).forEach(function (c) {
      const li = el('li', { class: 'node-cell' }, [c.name]);
      li.appendChild(el('span', { class: 'muted' }, [' @' + c.type]));
      if (c.name === netState.selectedCell) li.className = 'node-cell sel';
      li.addEventListener('click', function () {
        netState.selectedCell = c.name;
        netState.selectedNet = null;
        renderAll();
      });
      cellUl.appendChild(li);
    });
    if (cells.length > LIMIT_CELLS)
      cellUl.appendChild(el('li', { class: 'muted' },
        ['+' + (cells.length - LIMIT_CELLS) + ' more (lazy limit ' + LIMIT_CELLS + ')']));
    root.appendChild(cellUl);
    holder.appendChild(root);
  }

  function renderModuleChips() {
    const holder = document.getElementById('module-chips');
    holder.textContent = '';
    if (!DATA.netlist) return;
    const q = netState.query.toLowerCase();
    const names = Object.keys(DATA.netlist.modules).filter(function (m) {
      return !q || m.toLowerCase().indexOf(q) >= 0;
    });
    names.slice(0, 24).forEach(function (m) {
      holder.appendChild(el('button', {
        class: 'module-chip',
        onclick: function () {
          netState.module = m;
          netState.selectedCell = null;
          netState.selectedNet = null;
          renderAll();
        },
      }, [m]));
    });
    if (names.length > 24)
      holder.appendChild(el('span', { class: 'muted' },
        ['+' + (names.length - 24) + ' modules \u2014 use search']));
  }

  /* ---------------- layout canvas + toggleable overlays ---------------- */
  const canvas = document.getElementById('layout-canvas');
  const ctx = canvas.getContext('2d');
  const overlayState = {};
  Object.keys(DATA.layers || {}).forEach(function (id) {
    overlayState[id] = !!DATA.layers[id].default_on;
  });

  function drawLayout() {
    const die = (DATA.layout && DATA.layout.die_area_um) || [0, 0, 100, 100];
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    const dieW = (die[2] - die[0]) || 1, dieH = (die[3] - die[1]) || 1;
    const pad = 24;
    const scale = Math.min((rect.width - pad * 2) / dieW, (rect.height - pad * 2) / dieH);
    const ox = (rect.width - dieW * scale) / 2;
    const oy = (rect.height - dieH * scale) / 2;
    const px = function (x) { return ox + (x - die[0]) * scale; };
    const py = function (y) { return oy + (die[3] - y) * scale; };

    if (DATA.layout && DATA.layout.render_png) {
      const img = new Image();
      img.onload = function () {
        ctx.drawImage(img, ox, oy, dieW * scale, dieH * scale);
      };
      img.src = DATA.layout.render_png;
    }
    (DATA.layout && DATA.layout.tiles || []).forEach(function (tile) {
      ctx.fillStyle = 'rgba(90,130,160,0.16)';
      ctx.fillRect(px(tile.x_um), py(tile.y_um + tile.h_um),
        tile.w_um * scale, tile.h_um * scale);
      ctx.strokeStyle = '#243342';
      ctx.strokeRect(px(tile.x_um), py(tile.y_um + tile.h_um),
        tile.w_um * scale, tile.h_um * scale);
    });
    const cells = (DATA.layout && DATA.layout.cells) || [];
    cells.slice(0, LIMIT_DRAW).forEach(function (cell) {
      if (cell.x_um == null) return;
      const cw = Math.max((cell.w_um || 0.5) * scale, 1.5);
      const ch = Math.max((cell.h_um || 0.9) * scale, 1.5);
      ctx.globalAlpha = cell.is_macro ? 0.7 : 0.35;
      ctx.strokeStyle = cell.is_macro ? '#79c0ff' : '#2b4457';
      ctx.strokeRect(px(cell.x_um), py(cell.y_um + (cell.h_um || 0.9)), cw, ch);
      ctx.globalAlpha = 1;
    });
    ctx.strokeStyle = '#2f4457';
    ctx.lineWidth = 1.6;
    ctx.strokeRect(ox, oy, dieW * scale, dieH * scale);
    ctx.lineWidth = 1;

    const layers = DATA.layers || {};
    if (overlayState.rudy && layers.rudy) {
      const lyr = layers.rudy, maxv = lyr.legend.max || lyr.data.max_rudy || 1;
      lyr.data.cells.slice(0, LIMIT_DRAW).forEach(function (c) {
        const cell = cells.filter(function (cc) { return cc.name === c.instance; })[0];
        if (!cell || cell.x_um == null) return;
        ctx.globalAlpha = 0.5;
        ctx.fillStyle = colorizeValue(c.rudy / maxv, lyr.legend.colors);
        ctx.fillRect(px(cell.x_um), py(cell.y_um + (cell.h_um || 0.9)),
          Math.max((cell.w_um || 0.5) * scale, 2.5),
          Math.max((cell.h_um || 0.9) * scale, 2.5));
        ctx.globalAlpha = 1;
      });
    }
    if (overlayState.thermal && layers.thermal && layers.thermal.data.temp_grid_c) {
      const lyr = layers.thermal, grid = layers.thermal.data.temp_grid_c;
      const rows = grid.length, cols = grid[0].length;
      let minT = Infinity, maxT = -Infinity;
      grid.forEach(function (rowArr) {
        rowArr.forEach(function (t) {
          if (t < minT) minT = t;
          if (t > maxT) maxT = t;
        });
      });
      if (lyr.legend.min != null) minT = lyr.legend.min;
      if (lyr.legend.max != null) maxT = lyr.legend.max;
      const cw = dieW / cols * scale, chh = dieH / rows * scale;
      grid.forEach(function (rowArr, r) {
        rowArr.forEach(function (t, ci) {
          const tt = (t - minT) / ((maxT - minT) || 1);
          ctx.globalAlpha = 0.38;
          ctx.fillStyle = colorizeValue(tt, lyr.legend.colors);
          ctx.fillRect(ox + ci * cw, oy + r * chh, cw + 0.8, chh + 0.8);
          ctx.globalAlpha = 1;
        });
      });
    }
    if (overlayState.ir_drop && layers.ir_drop) {
      const lyr = layers.ir_drop, pts = lyr.data.points || [];
      const maxv = lyr.legend.max || 1;
      pts.slice(0, LIMIT_DRAW).forEach(function (p) {
        const drop = Math.max(0, lyr.data.supply_v - p.voltage_v);
        const tt = drop / maxv;
        ctx.beginPath();
        ctx.arc(px(p.x_um), py(p.y_um), 3.4, 0, Math.PI * 2);
        ctx.globalAlpha = 0.75;
        ctx.fillStyle = colorizeValue(tt, lyr.legend.colors);
        ctx.fill();
        ctx.globalAlpha = 1;
      });
    }
    if (overlayState.critical_path && layers.critical_path) {
      const lyr = layers.critical_path, pts = lyr.data.points || [];
      if (pts.length) {
        ctx.beginPath();
        pts.forEach(function (p, i) {
          const x = px(p.x_um), y = py(p.y_um);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = '#7ee787';
        ctx.lineWidth = 2.4;
        ctx.stroke();
        pts.forEach(function (p) {
          ctx.beginPath();
          ctx.arc(px(p.x_um), py(p.y_um), 5, 0, Math.PI * 2);
          ctx.fillStyle = '#56f0b8';
          ctx.fill();
          ctx.fillStyle = '#e6edf3';
          ctx.font = '10px ui-monospace, monospace';
          ctx.fillText(p.instance, px(p.x_um) + 7, py(p.y_um) - 7);
        });
        ctx.lineWidth = 1;
      }
    }
  }

  function buildOverlayBar() {
    const bar = document.getElementById('overlay-bar');
    bar.textContent = '';
    Object.keys(DATA.layers || {}).forEach(function (id) {
      const lyr = DATA.layers[id];
      const checkbox = el('input', { type: 'checkbox' });
      checkbox.checked = !!overlayState[id];
      checkbox.addEventListener('change', function () {
        overlayState[id] = checkbox.checked;
        drawLayout();
      });
      bar.appendChild(el('label', { class: 'toggle' }, [
        checkbox,
        el('span', {}, [lyr.label + ' ']),
        kindBadge(lyr.measurement_kind),
      ]));
      bar.appendChild(el('div', { class: 'legend' }, [
        el('span', {}, [lyr.legend.scale_label +
          ' (min ' + lyr.legend.min + ' / max ' + lyr.legend.max + ')']),
        el('div', { class: 'bar',
          style: 'background:' + colorRamp(lyr.legend.colors) }),
      ]));
    });
    if (!Object.keys(DATA.layers || {}).length)
      bar.appendChild(el('div', { class: 'muted' },
        ['No analysis layers supplied \u2014 layout geometry only.']));
    bar.appendChild(el('div', { class: 'muted', style: 'width:100%' }, [
      'Rule of Iron: every overlay carries its explicit measurement_kind badge \u2014 ' +
      'analytical heatmaps (RUDY, HotSpot) can never be mistaken for extracted maps.',
    ]));
  }

  /* ---------------- 14-gate signoff + coverage strip ---------------- */
  function buildSignoff() {
    const strip = document.getElementById('signoff-strip');
    strip.textContent = '';
    const s = (DATA.signoff && DATA.signoff.summary) || {};
    const statGrid = el('div', { class: 'stat-grid' });
    const mkStat = function (label, key, value) {
      return el('div', { class: 'stat' }, [
        el('span', { class: 'label' }, [label]),
        el('strong', {}, [String(value != null ? value : 'N/A')]),
        el('div', { class: 'muted' }, [key]),
      ]);
    };
    statGrid.appendChild(mkStat('Overall', 'status', s.overall));
    statGrid.appendChild(mkStat('Gates', 'total', s.total_gates));
    statGrid.appendChild(mkStat('Pass', 'PASS', s.pass));
    statGrid.appendChild(mkStat('Fail', 'FAIL', s.fail));
    statGrid.appendChild(mkStat('Skipped', 'SKIPPED', s.skipped));
    statGrid.appendChild(mkStat('Missing', 'MISSING', s.missing));
    statGrid.appendChild(el('div', { class: 'stat' }, [
      el('span', { class: 'label' }, ['Measurement']),
      kindBadge('post_route_extracted'),
    ]));
    strip.appendChild(statGrid);

    const grid = el('div', { class: 'gate-strip', style: 'margin-top:14px' });
    ((DATA.signoff && DATA.signoff.gates) || []).forEach(function (gate) {
      const cls = gate.status === 'PASS' ? 'ok'
        : gate.status === 'FAIL' ? 'bad' : 'muted';
      grid.appendChild(el('div', { class: 'gate' }, [
        el('span', { class: 'num' }, ['#' + gate.number]),
        el('span', { class: 'name' }, [gate.name]),
        el('span', { class: 'badge ' + cls }, [gate.status]),
        el('div', { class: 'muted' }, [gate.reason || '\u2014']),
        gate.measurement_kind
          ? kindBadge(gate.measurement_kind)
          : el('span', { class: 'badge muted' }, ['no evidence']),
      ]));
    });
    strip.appendChild(grid);

    const cov = DATA.coverage || {};
    strip.appendChild(el('h3', {},
      ['Coverage Strip (measurement_kind: rtl_coverage)']));
    const totals = cov.totals || {};
    const covGrid = el('div', {
      class: 'stat-grid',
      style: 'grid-template-columns:repeat(4,minmax(0,1fr))',
    });
    ['line', 'branch', 'toggle', 'user'].forEach(function (key) {
      const t = totals[key] || {};
      covGrid.appendChild(el('div', { class: 'stat' }, [
        el('span', { class: 'label' }, [key.toUpperCase()]),
        el('strong', {}, [t.pct != null ? t.pct.toFixed(1) + '%' : 'N/A']),
        el('div', { class: 'muted' },
          [t.hit != null ? t.hit + ' / ' + t.total : 'no evidence']),
      ]));
    });
    strip.appendChild(covGrid);
    if (cov.available) strip.appendChild(kindBadge('rtl_coverage'));
    else strip.appendChild(el('div', { class: 'muted' }, [
      'No coverage_summary.json supplied \u2014 data omitted, never fabricated.']));
  }

  function renderAll() {
    renderTree();
    renderModuleChips();
    drawSchematic();
    buildOverlayBar();
    buildSignoff();
    drawLayout();
  }

  document.getElementById('netlist-search').addEventListener('input', function (ev) {
    netState.query = ev.target.value.trim();
    renderAll();
  });
  window.addEventListener('resize', function () { drawLayout(); });

  renderAll();
})();
"""


def render_workbench_html(data: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Render the offline workbench HTML (self-contained, zero CDN).

    Data is embedded as escaped JSON inside ``<script type="application/json">``
    blocks; the page carries a strict CSP and no external resources.
    """
    safe_json = json.dumps(data, allow_nan=False).translate(
        str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"})
    )
    safe_manifest = json.dumps(manifest, allow_nan=False).translate(
        str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"})
    )
    js = (
        _JS.replace("__LIMIT_CELLS__", str(LIMIT_CELLS))
        .replace("__LIMIT_NETS__", str(LIMIT_NETS))
        .replace("__LIMIT_HIER_CHILDREN__", str(LIMIT_HIER_CHILDREN))
        .replace("__LIMIT_DRAW_CELLS__", str(LIMIT_DRAW_CELLS))
    )
    badges = " ".join(
        f'<span class="badge kind-badge {_esc(kind)}">{_esc(kind)}</span>'
        for kind in MEASUREMENT_KINDS
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>NeonSilicon Debug Workbench &middot; {_esc(data.get('design'))}</title>
<style>{_CSS}</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="brand">neon<span>Silicon</span> &middot; Debug Workbench</div>
    <div class="row">
      <span class="kicker">Phase D4 &#183; offline netlist / layout / signoff explorer</span>
      {badges}
    </div>
  </div>
</header>
<main class="wrap">
  <section class="card" id="signoff-summary">
    <h2>14-Gate Signoff + Coverage Strip</h2>
    <div id="signoff-strip"></div>
  </section>
  <section class="card" id="netlist-explorer">
    <h2>Hierarchical Netlist Explorer</h2>
    <div class="row">
      <input id="netlist-search" class="search-input" type="search"
             placeholder="search nets / cells / modules (lazy)"/>
      <div id="module-chips" class="topology grow"></div>
    </div>
    <div class="grid-2" style="margin-top:12px">
      <div>
        <h3>Hierarchy Tree (lazy expand)</h3>
        <div id="netlist-tree"></div>
      </div>
      <div>
        <h3>Module Drill-down Schematic</h3>
        <div id="schematic"></div>
      </div>
    </div>
    <p class="muted">naja-schematic-inspired explorer: every subtree and cell/net list
      expands lazily and is hard-capped, so multi-million-instance netlists never freeze
      the browser. Click a cell to select; click a net to highlight its wires; use the
      drill-down button to descend the hierarchy.</p>
  </section>
  <section class="card" id="layout">
    <h2>Physical Layout + Multi-Overlay Heatmaps</h2>
    <div class="overlay-bar" id="overlay-bar"></div>
    <canvas id="layout-canvas"></canvas>
    <p class="muted">Die / macro / cell geometry is decoded from DEF or floorplan tiles;
      the embedded OpenROAD PNG is only a backdrop. Overlays toggle independently &#8212;
      each carries its <code>measurement_kind</code> badge and a color-scale legend.</p>
  </section>
</main>
<script type="application/json" id="workbench-data">{safe_json}</script>
<script type="application/json" id="workbench-manifest">{safe_manifest}</script>
<script>{js}</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NeonSilicon offline debug workbench")
    parser.add_argument("--design", default="design", help="Design name for the header")
    parser.add_argument("--yosys-json", type=Path, help="Yosys write_json netlist dump")
    parser.add_argument("--verilog", type=Path,
                        help="Post-route gate-level *.nl.v netlist")
    parser.add_argument("--top", help="Top module name (auto-detected when omitted)")
    parser.add_argument("--def", dest="def_path", type=Path,
                        help="DEF: die area, rows, cell/macro placement")
    parser.add_argument("--floorplan", type=Path,
                        help="HotSpot-style .flp tile geometry (MKS -> um)")
    parser.add_argument("--render-png", type=Path, help="OpenROAD PNG backdrop")
    parser.add_argument("--sta", type=Path,
                        help="OpenSTA/OpenROAD max.rpt (critical path)")
    parser.add_argument("--irdrop-csv", type=Path,
                        help="PDNSim net-VDD.csv IR-drop layer")
    parser.add_argument("--irdrop-rpt", type=Path, help="PDNSim irdrop.rpt summary")
    parser.add_argument("--power-signoff", type=Path,
                        help="power_signoff.json (thermal grid + pdnsim summary)")
    parser.add_argument("--scorecard", type=Path, help="signoff_scorecard.json")
    parser.add_argument("--metrics", type=Path, help="LibreLane metrics.json")
    parser.add_argument("--coverage", type=Path, help="coverage_summary.json")
    parser.add_argument("--out-dir", type=Path,
                        help="Output dir for workbench.html + workbench_manifest.json")
    parser.add_argument("--out", type=Path, help="Explicit workbench.html path")
    args = parser.parse_args(argv)

    data = build_workbench(
        design=args.design,
        yosys_json=args.yosys_json,
        verilog=args.verilog,
        netlist_top=args.top,
        def_path=args.def_path,
        floorplan_path=args.floorplan,
        render_png=args.render_png,
        sta_report=args.sta,
        irdrop_csv=args.irdrop_csv,
        irdrop_rpt=args.irdrop_rpt,
        power_signoff=args.power_signoff,
        scorecard=args.scorecard,
        metrics=args.metrics,
        coverage=args.coverage,
    )
    manifest = build_workbench_manifest(data)

    out_dir = Path(args.out_dir) if args.out_dir else Path("build/workbench")
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = Path(args.out) if args.out else out_dir / "workbench.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "workbench_manifest.json"

    html_path.write_text(render_workbench_html(data, manifest), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    layer_summary = ", ".join(
        f"{lid}={entry['measurement_kind']}" for lid, entry in manifest["layers"].items()
    )
    print(f"workbench: {html_path} ({html_path.stat().st_size} bytes)")
    print(f"manifest : {manifest_path}")
    print(f"layers   : {layer_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
