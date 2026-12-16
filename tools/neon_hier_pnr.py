#!/usr/bin/env python3
"""Bottom-up hierarchical macro hardening & cluster assembly orchestrator (Phase C2).

Stage 1 (Leaf / Tile Macro Hardening):
  Hardens leaf blocks or tiles (e.g. ``mxdot_gemm_tile``, ``gpt_oss_vec_simd``,
  ``e2m1_mul_asic``, ``vec_add_fp32``, ``mxdot_fma``, or arbitrary SKY130/ASAP7
  blocks) into reusable hardened macros:
    - ``<design>.odb`` / ``<design>.def`` / ``<design>.nl.v``
    - ``<design>.spef`` (OpenRCX post-route extracted parasitics)
    - ``<design>.lef``  (abstract LEF via ``write_abstract_lef``)
    - ``<design>.lib``  (black-box timing model via ``write_timing_model``)
    - ``metrics.json``  (METRICS2.1 with explicit ``measurement_kind``)

Stage 2 (Cluster / Top Assembly):
  Generates OpenROAD parent-level Tcl that reads hardened leaf macro ``.lef`` +
  ``.lib`` abstracts (plus optional SRAM macro abstracts from ``neon_sram_macro``),
  places macros with grid-snapped halo/blockage constraints, runs top-level PDN,
  routing, and parent-level STA across macro boundaries, and emits a structured
  JSON hierarchy report (``hier_pnr_report.json``).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

try:
    from tools import neon_floorplan, neon_openroad_tile, neon_sram_macro
except ImportError:
    import neon_floorplan  # type: ignore[no-redef]
    import neon_openroad_tile  # type: ignore[no-redef]
    import neon_sram_macro  # type: ignore[no-redef]


_VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SramSpec:
    """Optional SRAM macro abstract to include in a tile or cluster."""

    name: str
    depth: int
    width: int
    count: int = 1
    ports: int = 1


@dataclass(frozen=True)
class LeafBlockSpec:
    """Specification for Stage 1 leaf/tile macro hardening."""

    name: str
    pdk: str
    clock_period_ns: float
    clock_port: str = "clk"
    netlist: Path | None = None
    rtl_files: tuple[Path, ...] = ()
    utilization: float = 35.0
    aspect_ratio: float = 1.0
    core_space_um: float | None = None
    bloat_occupied_layers: bool = True
    sram_macros: tuple[SramSpec, ...] = ()
    estimated_width_um: float | None = None
    estimated_height_um: float | None = None


@dataclass(frozen=True)
class MacroInstanceSpec:
    """Placement and instantiation record for a macro inside a parent design."""

    macro_name: str
    inst_name: str
    width_um: float
    height_um: float
    x_um: float
    y_um: float
    orient: str = "R0"
    kind: str = "leaf_macro"


@dataclass(frozen=True)
class BlockPreset:
    """Built-in NeonSilicon block presets for hierarchical hardening."""

    name: str
    default_pdk: str
    clock_port: str
    default_clock_period_ns: float
    rtl_files: tuple[str, ...]
    default_netlist: str | None = None
    estimated_width_um: float = 80.0
    estimated_height_um: float = 80.0
    description: str = ""


BLOCK_PRESETS: dict[str, BlockPreset] = {
    "e2m1_mul_asic": BlockPreset(
        name="e2m1_mul_asic",
        default_pdk="sky130",
        clock_port="clk",
        default_clock_period_ns=10.0,
        rtl_files=("rtl/mx/e2m1_mul.sv", "asic/e2m1_mul/top.sv"),
        estimated_width_um=60.0,
        estimated_height_um=60.0,
        description="Registered E2M1 FP4 multiplier leaf macro",
    ),
    "vec_add_fp32": BlockPreset(
        name="vec_add_fp32",
        default_pdk="sky130",
        clock_port="clk",
        default_clock_period_ns=10.0,
        rtl_files=("rtl/norm/vec_add_fp32.sv",),
        estimated_width_um=140.0,
        estimated_height_um=140.0,
        description="FP32 residual vector adder leaf macro",
    ),
    "mxdot_fma": BlockPreset(
        name="mxdot_fma",
        default_pdk="asap7",
        clock_port="clk",
        default_clock_period_ns=1.25,
        rtl_files=("rtl/mx/mxdot_gemm_tile.sv",),
        default_netlist="build/grid/mxdot_fma.v",
        estimated_width_um=32.0,
        estimated_height_um=32.0,
        description="ASAP7 MXFP4 FMA datapath macro",
    ),
    "mxdot_gemm_tile": BlockPreset(
        name="mxdot_gemm_tile",
        default_pdk="asap7",
        clock_port="clk",
        default_clock_period_ns=1.5,
        rtl_files=("rtl/mx/e2m1_mul.sv", "rtl/mx/mxdot_gemm_tile.sv"),
        estimated_width_um=120.0,
        estimated_height_um=120.0,
        description="MXFP4 GEMM compute tile macro",
    ),
    "gpt_oss_vec_simd": BlockPreset(
        name="gpt_oss_vec_simd",
        default_pdk="asap7",
        clock_port="clk",
        default_clock_period_ns=1.5,
        rtl_files=(
            "rtl/norm/rmsnorm_lut.sv",
            "rtl/norm/vec_add_fp32.sv",
            "rtl/act/swiglu_pwl64.sv",
            "rtl/attn/rope_yarn.sv",
            "rtl/top/gpt_oss_vec_simd.sv",
        ),
        estimated_width_um=160.0,
        estimated_height_um=160.0,
        description="GPT-OSS vector SIMD tile macro",
    ),
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _tcl_quote(value: str | Path) -> str:
    text = str(value).replace("\\", "/")
    text = text.replace('"', '\\"').replace("$", "\\$").replace("[", "\\[")
    return f'"{text}"'


def _validate_identifier(name: str, label: str) -> None:
    if not name or not _VALID_NAME_RE.match(name):
        raise ValueError(f"Invalid {label} {name!r}: must be a non-empty Verilog identifier")


def resolve_openroad_command(openroad_cmd: str | None = None) -> list[str] | None:
    """Resolve the OpenROAD command vector (explicit cmd, librelane.sh, or direct binary)."""
    def _normalize_cmd(raw: str) -> list[str] | None:
        cleaned = raw.strip()
        if not cleaned:
            return None
        parts = shlex.split(cleaned)
        if parts and ("/" in parts[0] or "\\" in parts[0]):
            cand = Path(parts[0])
            if not cand.is_absolute():
                if cand.exists():
                    parts[0] = str(cand.resolve())
                elif (_REPO_ROOT / cand).exists():
                    parts[0] = str((_REPO_ROOT / cand).resolve())
        return parts

    if openroad_cmd is not None:
        return _normalize_cmd(openroad_cmd)

    env_cmd = os.environ.get("NEON_OPENROAD_CMD")
    if env_cmd is not None:
        return _normalize_cmd(env_cmd)

    direct = neon_openroad_tile.find_openroad()
    if direct:
        return [direct]

    librelane_sh = _REPO_ROOT / "asic" / "librelane.sh"
    if librelane_sh.is_file() and os.access(librelane_sh, os.X_OK):
        return [str(librelane_sh.resolve()), "openroad"]
    return None


def synthesize_leaf_rtl(
    *,
    design: str,
    pdk: str,
    rtl_files: tuple[Path, ...],
    out_netlist: Path,
    log_path: Path,
    pdk_views: dict[str, Any] | None = None,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    """Synthesize SystemVerilog/Verilog RTL into a gate-level netlist via Yosys."""
    _validate_identifier(design, "design")
    if pdk not in neon_openroad_tile.TILE_PDKS:
        raise ValueError(f"Unsupported pdk {pdk!r}")
    if not rtl_files:
        raise ValueError("rtl_files must be non-empty for synthesis")

    views = pdk_views or neon_openroad_tile.resolve_pdk_views(pdk)
    std_libs = [Path(p) for p in views.get("std_libs", [])]
    if not std_libs or not all(p.is_file() for p in std_libs):
        raise FileNotFoundError(f"PDK liberty files not found for {pdk}: {std_libs}")

    yosys_bin = shutil.which("yosys")
    if not yosys_bin:
        raise FileNotFoundError("yosys binary not found on PATH")

    out_netlist.parent.mkdir(parents=True, exist_ok=True)
    ys_path = out_netlist.with_suffix(".ys")

    # Select dfflibmap / abc libraries (ASAP7 splits SEQ vs combinational libs)
    if pdk == "asap7":
        seq_libs = [p for p in std_libs if "_SEQ_" in p.name]
        comb_libs = [p for p in std_libs if "_SEQ_" not in p.name]
        dff_lib = seq_libs[0] if seq_libs else std_libs[0]
        abc_lib = comb_libs[0] if comb_libs else std_libs[0]
    else:
        dff_lib = std_libs[0]
        abc_lib = std_libs[0]

    slang_plugin = Path("/opt/oss-cad-suite/share/yosys/plugins/slang.so")
    rtl_args = " ".join(str(p.resolve()) for p in rtl_files)

    ys_lines: list[str] = [f"# Generated by tools/neon_hier_pnr.py for {design} ({pdk})"]
    if slang_plugin.is_file():
        ys_lines.extend([
            f"plugin -i {slang_plugin}",
            f"read_slang --top {design} {rtl_args}",
        ])
    else:
        ys_lines.append(f"read_verilog -sv {rtl_args}")
        ys_lines.append(f"hierarchy -check -top {design}")

    ys_lines.extend([
        f"synth -top {design} -flatten",
        f"dfflibmap -liberty {dff_lib}",
        f"abc -liberty {abc_lib}",
        "setundef -zero",
        "opt_clean -purge",
        f"write_verilog -noattr -noexpr -nohex -nodec {out_netlist}",
        "stat",
    ])
    ys_path.write_text("\n".join(ys_lines) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [yosys_bin, "-s", str(ys_path)],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    log_path.write_text(combined, encoding="utf-8")
    if proc.returncode != 0 or not out_netlist.is_file():
        raise RuntimeError(
            f"Yosys synthesis failed for {design} (rc={proc.returncode}); see {log_path}"
        )

    return {
        "ok": True,
        "design": design,
        "pdk": pdk,
        "netlist": str(out_netlist),
        "script": str(ys_path),
        "log": str(log_path),
        "netlist_bytes": out_netlist.stat().st_size,
    }


def generate_macro_sdc(
    design: str,
    pdk: str,
    clock_period_ns: float,
    clock_port: str = "clk",
) -> str:
    """Generate an OpenSTA/OpenROAD SDC file for a leaf macro or parent cluster."""
    cfg = neon_openroad_tile.TILE_PDKS[pdk]
    io_delay = min(cfg.default_io_delay_ns, 0.20 * clock_period_ns)
    slew = min(cfg.default_slew_ns, 0.05 * clock_period_ns)
    period_str = f"{clock_period_ns:.6g}"
    lines = [
        f"# Generated by tools/neon_hier_pnr.py (pdk: {pdk}, design: {design})",
        "set_units -time ns",
        f"set clk_ports [get_ports -quiet {clock_port}]",
        "if {[llength $clk_ports] > 0} {",
        f"  create_clock -name {clock_port} -period {period_str} $clk_ports",
        f"  set non_clk_inputs [all_inputs -no_clocks]",
        f"  if {{[llength $non_clk_inputs] > 0}} {{",
        f"    set_input_delay -clock {clock_port} {io_delay:.4g} $non_clk_inputs",
        f"    set_input_transition {slew:.4g} $non_clk_inputs",
        "  }",
        f"  if {{[llength [all_outputs]] > 0}} {{",
        f"    set_output_delay -clock {clock_port} {io_delay:.4g} [all_outputs]",
        f"    set_load {cfg.default_load_unit_val:.4g} [all_outputs]",
        "  }",
        "}",
        "",
    ]
    return "\n".join(lines)


def _generate_leaf_pdn_tcl_lines(
    pdk: str,
    pdk_views: dict[str, Any],
    *,
    has_child_macros: bool = False,
) -> list[str]:
    """Generate PDN Tcl lines suitable for leaf macros (including compact blocks)."""
    cfg = neon_openroad_tile.TILE_PDKS[pdk]
    if pdk == "asap7":
        return neon_openroad_tile.generate_pdn_tcl_lines(
            pdk, pdk_views, include_macros=has_child_macros
        )

    # SKY130 leaf macro PDN: compact pitch ensures stripes fit even on small macros
    lines = [
        "# Power delivery network (PDN), global connections, and tapcells",
        "add_global_connection -net {VPWR} -inst_pattern {.*} -pin_pattern {^VPWR$} -power",
        "add_global_connection -net {VPWR} -inst_pattern {.*} -pin_pattern {^VPB$}",
        "add_global_connection -net {VGND} -inst_pattern {.*} -pin_pattern {^VGND$} -ground",
        "add_global_connection -net {VGND} -inst_pattern {.*} -pin_pattern {^VNB$}",
        f"tapcell -distance {cfg.tapcell_distance:g} "
        f"-tapcell_master {cfg.tapcell_master} -endcap_master {cfg.endcap_master}",
        "global_connect",
        "set_voltage_domain -name {CORE} -power {VPWR} -ground {VGND}",
        "define_pdn_grid -name {stdcell_grid} -voltage_domains {CORE} -pins {met5}",
        "add_pdn_stripe -grid {stdcell_grid} -layer {met1} -width {0.48} -pitch {5.44} -offset {0} -followpins",
        "add_pdn_stripe -grid {stdcell_grid} -layer {met4} -width {1.6} -spacing {1.6} -pitch {18.0} -offset {3.0}",
        "add_pdn_stripe -grid {stdcell_grid} -layer {met5} -width {1.6} -spacing {1.6} -pitch {18.0} -offset {3.0}",
        "add_pdn_connect -grid {stdcell_grid} -layers {met1 met4}",
        "add_pdn_connect -grid {stdcell_grid} -layers {met4 met5}",
    ]
    if has_child_macros:
        lines.extend([
            "define_pdn_grid -name {macro_grid} -voltage_domains {CORE} -macro -orient {R0 R180 MX MY} -halo {2.0 2.0 2.0 2.0} -default",
            "add_pdn_connect -grid {macro_grid} -layers {met4 met5}",
        ])
    lines.append("pdngen")
    return lines


def generate_harden_macro_tcl(
    spec: LeafBlockSpec,
    *,
    netlist_path: Path,
    sdc_path: Path,
    pdk_views: dict[str, Any],
    child_macro_lefs: list[Path] | None = None,
    child_macro_libs: list[Path] | None = None,
) -> str:
    """Emit Stage 1 OpenROAD Tcl script to harden a leaf/tile block into a reusable macro."""
    cfg = neon_openroad_tile.TILE_PDKS[spec.pdk]
    core_space = (
        spec.core_space_um
        if spec.core_space_um is not None
        else (2.16 if spec.pdk == "asap7" else 10.88)
    )
    child_lefs = child_macro_lefs or []
    child_libs = child_macro_libs or []

    lines = [
        f"# Generated by tools/neon_hier_pnr.py — Stage 1 Leaf Macro Hardening",
        f"# Design: {spec.name}, PDK: {spec.pdk}, Clock: {spec.clock_period_ns:g} ns",
        "set out_dir [file dirname [file normalize [info script]]]",
        f'set design "{spec.name}"',
        "",
        "# 1. Load PDK technology/stdcell views and any child macro abstracts",
        f"read_lef {_tcl_quote(pdk_views['tech_lef'])}",
        f"read_lef {_tcl_quote(pdk_views['std_lef'])}",
    ]
    for extra_lef in pdk_views.get("extra_std_lefs", []):
        lines.append(f"read_lef {_tcl_quote(extra_lef)}")
    for clef in child_lefs:
        lines.append(f"read_lef {_tcl_quote(clef)}")

    for lib_path in pdk_views["std_libs"]:
        lines.append(f"read_liberty {_tcl_quote(lib_path)}")
    for clib in child_libs:
        lines.append(f"read_liberty {_tcl_quote(clib)}")

    lines.extend([
        "",
        "# 2. Read synthesized netlist, link design, and apply SDC constraints",
        f"read_verilog {_tcl_quote(netlist_path)}",
        "link_design $design",
        f"read_sdc [file join $out_dir {_tcl_quote(sdc_path.name)}]",
        "",
        "# 3. Initialize floorplan, routing tracks, RC, and PDN",
        f"initialize_floorplan -utilization {spec.utilization:g} "
        f"-aspect_ratio {spec.aspect_ratio:g} -core_space {core_space:g} -site {cfg.site_name}",
    ])
    if pdk_views.get("make_tracks_tcl"):
        lines.append(f"source {_tcl_quote(pdk_views['make_tracks_tcl'])}")
    else:
        lines.append("make_tracks")
    if pdk_views.get("set_rc_tcl"):
        lines.append(f"source {_tcl_quote(pdk_views['set_rc_tcl'])}")
    elif spec.pdk == "sky130":
        lines.extend([
            "set_wire_rc -signal -layer met2",
            "set_wire_rc -clock -layer met5",
        ])

    lines.append("")
    lines.extend(
        _generate_leaf_pdn_tcl_lines(
            spec.pdk, pdk_views, has_child_macros=bool(child_lefs)
        )
    )

    lines.extend([
        "",
        "# 4. Pin placement, global/detailed placement, and pre-CTS repair",
        f"set_routing_layers -signal {cfg.signal_layers} -clock {cfg.clock_layers}",
        f"set_global_routing_layer_adjustment {cfg.signal_layers} 0.25",
        f"place_pins -hor_layers {cfg.hor_layers} -ver_layers {cfg.ver_layers}",
        "global_placement -density 0.55",
        "estimate_parasitics -placement",
        "repair_design",
        "detailed_placement",
        "repair_timing -setup",
        "detailed_placement",
        "",
        "# 5. Clock tree synthesis and post-CTS setup/hold repair",
        "if {[llength [all_clocks]] > 0} {",
        f"  clock_tree_synthesis -buf_list {{{cfg.cts_buf_list}}} -root_buf {cfg.cts_root_buf}",
        "  set_propagated_clock [all_clocks]",
        "  detailed_placement",
        "  estimate_parasitics -placement",
        "  repair_timing -setup -hold",
        "  detailed_placement",
        "}",
        "check_placement",
        "",
        "# 6. Global routing, post-GRT timing repair, detailed routing, and fillers",
        'global_route -guide_file [file join $out_dir "route.guide"]',
        "estimate_parasitics -global_routing",
        "repair_timing -setup -hold",
        "detailed_placement",
        'global_route -guide_file [file join $out_dir "route.guide"]',
        'detailed_route -output_drc [file join $out_dir "drc.rpt"]',
    ])
    if cfg.filler_cells:
        filler_list = " ".join(cfg.filler_cells)
        lines.append(f"filler_placement {{{filler_list}}}")
    lines.append("global_connect")

    lines.extend([
        "",
        "# 7. OpenRCX parasitic extraction and post-route SPEF annotation",
    ])
    if pdk_views.get("rcx_rules"):
        lines.append(f"extract_parasitics -ext_model_file {_tcl_quote(pdk_views['rcx_rules'])}")
    else:
        lines.append("extract_parasitics")
    lines.extend([
        'write_spef [file join $out_dir "${design}.spef"]',
        'read_spef [file join $out_dir "${design}.spef"]',
        "",
        "# 8. Signoff timing & area reports",
        "report_design_area",
        "report_wns",
        "report_tns",
        "report_worst_slack -max -digits 3",
        "report_worst_slack -min -digits 3",
        "report_checks -path_delay max -digits 3",
        "report_checks -path_delay min -digits 3",
        "",
        "# 9. Emit reusable hardened macro views (.odb, .def, .nl.v, .lef, .lib)",
        'write_db [file join $out_dir "${design}.odb"]',
        'write_def [file join $out_dir "${design}.def"]',
        'write_verilog [file join $out_dir "${design}.nl.v"]',
    ])
    bloat_flag = "-bloat_occupied_layers " if spec.bloat_occupied_layers else ""
    lines.extend([
        f'write_abstract_lef {bloat_flag}[file join $out_dir "${{design}}.lef"]',
        'write_timing_model -library_name $design -cell_name $design [file join $out_dir "${design}.lib"]',
        'puts "NEON_MACRO_HARDENED $design"',
        "",
    ])
    return "\n".join(lines)


def parse_lef_macro_summary(lef_path: Path, expected_macro: str | None = None) -> dict[str, Any]:
    """Parse a LEF file to extract MACRO name, SIZE (W x H um), and PIN names."""
    if not lef_path.is_file():
        return {"verified": False, "error": "missing_lef"}

    text = lef_path.read_text(encoding="utf-8", errors="replace")
    m_macro = re.search(r"^\s*MACRO\s+(\S+)", text, re.MULTILINE)
    m_size = re.search(
        r"^\s*SIZE\s+([0-9]+(?:\.[0-9]+)?)\s+BY\s+([0-9]+(?:\.[0-9]+)?)\s*;",
        text,
        re.MULTILINE,
    )
    pins = re.findall(r"^\s*PIN\s+(\S+)", text, re.MULTILINE)
    has_obs = bool(re.search(r"^\s*OBS\b", text, re.MULTILINE))
    macro_name = m_macro.group(1) if m_macro else None
    width_um = float(m_size.group(1)) if m_size else None
    height_um = float(m_size.group(2)) if m_size else None
    name_ok = macro_name is not None and (expected_macro is None or macro_name == expected_macro)
    verified = bool(name_ok and width_um and height_um and width_um > 0 and height_um > 0 and len(pins) > 0)

    return {
        "verified": verified,
        "macro_name": macro_name,
        "width_um": width_um,
        "height_um": height_um,
        "area_um2": round(width_um * height_um, 3) if (width_um and height_um) else None,
        "pin_count": len(pins),
        "pins": pins,
        "has_obs": has_obs,
        "bytes": lef_path.stat().st_size,
    }


def parse_lib_macro_summary(lib_path: Path, expected_cell: str | None = None) -> dict[str, Any]:
    """Parse a Liberty (.lib) timing model to verify cell, pins, and timing arcs."""
    if not lib_path.is_file():
        return {"verified": False, "error": "missing_lib"}

    text = lib_path.read_text(encoding="utf-8", errors="replace")
    m_lib = re.search(r'library\s*\(\s*"?([^"\s)]+)"?\s*\)', text)
    m_cell = re.search(r'cell\s*\(\s*"?([^"\s)]+)"?\s*\)', text)
    pin_matches = re.findall(r'pin\s*\(\s*"?([^"\s)]+)"?\s*\)', text)
    bus_matches = re.findall(r'bus\s*\(\s*"?([^"\s)]+)"?\s*\)', text)
    timing_arcs = len(re.findall(r"\btiming\s*\(\s*\)", text))

    cell_name = m_cell.group(1) if m_cell else None
    name_ok = cell_name is not None and (expected_cell is None or cell_name == expected_cell)
    verified = bool(name_ok and (len(pin_matches) + len(bus_matches)) > 0 and timing_arcs > 0)

    return {
        "verified": verified,
        "library_name": m_lib.group(1) if m_lib else None,
        "cell_name": cell_name,
        "pin_count": len(pin_matches),
        "bus_count": len(bus_matches),
        "timing_arc_count": timing_arcs,
        "bytes": lib_path.stat().st_size,
    }


def parse_openroad_log_metrics(log_text: str, drc_rpt_path: Path | None = None) -> dict[str, Any]:
    """Extract timing, area, and DRC metrics from an OpenROAD execution log."""
    num = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

    def _last_float(pattern: str) -> float | None:
        matches = re.findall(pattern, log_text, re.IGNORECASE | re.MULTILINE)
        if not matches:
            return None
        try:
            val = float(matches[-1])
        except ValueError:
            return None
        return val if math.isfinite(val) else None

    wns_ns = _last_float(rf"^\s*wns(?:\s+max)?\s+({num})")
    tns_ns = _last_float(rf"^\s*tns(?:\s+max)?\s+({num})")
    setup_ws = _last_float(rf"^\s*worst\s+slack\s+max\s+({num})")
    hold_ws = _last_float(rf"^\s*worst\s+slack\s+min\s+({num})")
    if setup_ws is None:
        setup_ws = wns_ns

    m_area = re.findall(
        rf"Design\s+area\s+({num})\s+um?\^2\s+({num})%\s+utilization",
        log_text,
        re.IGNORECASE,
    )
    design_area_um2 = float(m_area[-1][0]) if m_area else None
    utilization_pct = float(m_area[-1][1]) if m_area else None

    drc_errors: int | None = None
    if drc_rpt_path is not None and drc_rpt_path.is_file():
        drc_text = drc_rpt_path.read_text(encoding="utf-8", errors="replace")
        drc_errors = len(re.findall(r"^\s*violation\s+type:", drc_text, re.IGNORECASE | re.MULTILINE))
    else:
        m_drc = re.findall(r"Number\s+of\s+violations\s*=\s*(\d+)", log_text, re.IGNORECASE)
        if m_drc:
            drc_errors = int(m_drc[-1])

    return {
        "wns_ns": wns_ns,
        "tns_ns": tns_ns,
        "setup_ws_ns": setup_ws,
        "hold_ws_ns": hold_ws,
        "design_area_um2": design_area_um2,
        "utilization_pct": utilization_pct,
        "drc_errors": drc_errors,
    }


def _merge_or_metrics_json(
    or_metrics_path: Path,
    log_metrics: dict[str, Any],
    *,
    design: str,
    pdk: str,
    clock_period_ns: float,
    measurement_kind: str,
    lef_summary: dict[str, Any],
    lib_summary: dict[str, Any],
    lef_path: Path,
    lib_path: Path,
) -> dict[str, Any]:
    """Normalize OpenROAD -metrics JSON + log metrics into METRICS2.1 schema."""
    raw: dict[str, Any] = {}
    if or_metrics_path.is_file():
        try:
            raw = json.loads(or_metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raw = {}

    die_area = raw.get("design__die__area") or lef_summary.get("area_um2")
    core_area = raw.get("design__core__area")
    inst_area = raw.get("design__instance__area") or log_metrics.get("design_area_um2")
    inst_count = raw.get("design__instance__count")
    drc_val = raw.get("detailedroute__route__drc_errors")
    if drc_val is None:
        drc_val = log_metrics.get("drc_errors")

    return {
        "metrics_version": "METRICS2.1",
        "measurement_kind": measurement_kind,
        "design__name": design,
        "design__pdk": pdk,
        "design__die__area": die_area,
        "design__core__area": core_area,
        "design__instance__area": inst_area,
        "design__instance__count": inst_count,
        "design__instance__utilization": (
            round(log_metrics["utilization_pct"] / 100.0, 4)
            if log_metrics.get("utilization_pct") is not None
            else raw.get("design__instance__utilization")
        ),
        "clock__period__ns": clock_period_ns,
        "timing__setup__ws": log_metrics.get("setup_ws_ns"),
        "timing__setup__wns": log_metrics.get("wns_ns"),
        "timing__setup__tns": log_metrics.get("tns_ns"),
        "timing__hold__ws": log_metrics.get("hold_ws_ns"),
        "route__drc_errors": drc_val,
        "macro__width_um": lef_summary.get("width_um"),
        "macro__height_um": lef_summary.get("height_um"),
        "macro__abstract__lef": str(lef_path) if lef_path.is_file() else None,
        "macro__abstract__lib": str(lib_path) if lib_path.is_file() else None,
        "macro__abstract__lef_verified": bool(lef_summary.get("verified")),
        "macro__abstract__lib_verified": bool(lib_summary.get("verified")),
        "openroad_raw_metrics": raw,
    }


def harden_leaf_macro(
    spec: LeafBlockSpec,
    out_dir: str | Path,
    *,
    execute: bool = False,
    openroad_cmd: str | None = None,
    threads: int = 4,
    timeout_sec: int = 600,
) -> dict[str, Any]:
    """Stage 1: Generate scripts and optionally execute OpenROAD leaf macro hardening."""
    _validate_identifier(spec.name, "design")
    if spec.pdk not in neon_openroad_tile.TILE_PDKS:
        raise ValueError(f"Unsupported pdk {spec.pdk!r}")
    if not math.isfinite(spec.clock_period_ns) or spec.clock_period_ns <= 0:
        raise ValueError(f"clock_period_ns must be > 0, got {spec.clock_period_ns!r}")

    macro_dir = Path(out_dir)
    macro_dir.mkdir(parents=True, exist_ok=True)
    pdk_views = neon_openroad_tile.resolve_pdk_views(spec.pdk)

    # Generate optional child SRAM macros inside this tile
    child_lefs: list[Path] = []
    child_libs: list[Path] = []
    for sram in spec.sram_macros:
        sram_res = neon_sram_macro.generate_macro(
            name=sram.name,
            depth=sram.depth,
            width=sram.width,
            pdk=spec.pdk,
            ports=sram.ports,
            out_dir=macro_dir / "sram",
        )
        child_lefs.append(Path(sram_res["files"]["lef"]))
        child_libs.append(Path(sram_res["files"]["lib"]))

    # Resolve or synthesize leaf netlist
    synth_info: dict[str, Any] | None = None
    if spec.netlist is not None:
        netlist_path = Path(spec.netlist).resolve()
    elif spec.rtl_files and execute:
        netlist_path = (macro_dir / f"{spec.name}_synth.v").resolve()
        synth_info = synthesize_leaf_rtl(
            design=spec.name,
            pdk=spec.pdk,
            rtl_files=spec.rtl_files,
            out_netlist=netlist_path,
            log_path=macro_dir / "yosys_synth.log",
            pdk_views=pdk_views,
        )
    else:
        netlist_path = macro_dir / f"{spec.name}_synth.v"

    sdc_path = macro_dir / "macro.sdc"
    sdc_path.write_text(
        generate_macro_sdc(
            design=spec.name,
            pdk=spec.pdk,
            clock_period_ns=spec.clock_period_ns,
            clock_port=spec.clock_port,
        ),
        encoding="utf-8",
    )

    tcl_path = macro_dir / "harden_macro.tcl"
    tcl_path.write_text(
        generate_harden_macro_tcl(
            spec,
            netlist_path=netlist_path,
            sdc_path=sdc_path,
            pdk_views=pdk_views,
            child_macro_lefs=child_lefs,
            child_macro_libs=child_libs,
        ),
        encoding="utf-8",
    )

    odb_path = macro_dir / f"{spec.name}.odb"
    def_path = macro_dir / f"{spec.name}.def"
    nl_path = macro_dir / f"{spec.name}.nl.v"
    spef_path = macro_dir / f"{spec.name}.spef"
    lef_path = macro_dir / f"{spec.name}.lef"
    lib_path = macro_dir / f"{spec.name}.lib"
    drc_path = macro_dir / "drc.rpt"
    or_metrics_path = macro_dir / "or_metrics.json"
    log_path = macro_dir / "harden.log"
    metrics_path = macro_dir / "metrics.json"

    status = "dry_run"
    returncode: int | None = None
    cmd_used: list[str] | None = None
    log_metrics: dict[str, Any] = {}

    if execute:
        or_cmd = resolve_openroad_command(openroad_cmd)
        if or_cmd is None:
            status = "openroad_not_found"
        else:
            cmd_used = [
                *or_cmd,
                "-no_init",
                "-exit",
                "-threads",
                str(threads),
                "-metrics",
                str(or_metrics_path.resolve()),
                str(tcl_path.resolve()),
            ]
            proc = subprocess.run(
                cmd_used,
                cwd=str(macro_dir.resolve()),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            returncode = proc.returncode
            combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            log_path.write_text(combined, encoding="utf-8")
            log_metrics = parse_openroad_log_metrics(combined, drc_path)
            if (
                proc.returncode == 0
                and f"NEON_MACRO_HARDENED {spec.name}" in combined
                and lef_path.is_file()
                and lib_path.is_file()
                and spef_path.is_file()
            ):
                status = "hardened"
            else:
                status = "failed"

    lef_summary = parse_lef_macro_summary(lef_path, expected_macro=spec.name)
    lib_summary = parse_lib_macro_summary(lib_path, expected_cell=spec.name)

    is_extracted = (
        status == "hardened"
        and spef_path.is_file()
        and lef_summary.get("verified") is True
        and lib_summary.get("verified") is True
    )
    measurement_kind = "post_route_extracted" if is_extracted else "pre_route_estimate"

    metrics_payload = _merge_or_metrics_json(
        or_metrics_path,
        log_metrics,
        design=spec.name,
        pdk=spec.pdk,
        clock_period_ns=spec.clock_period_ns,
        measurement_kind=measurement_kind,
        lef_summary=lef_summary,
        lib_summary=lib_summary,
        lef_path=lef_path,
        lib_path=lib_path,
    )
    _write_json(metrics_path, metrics_payload)

    est_w = lef_summary.get("width_um") or spec.estimated_width_um or (40.0 if spec.pdk == "asap7" else 80.0)
    est_h = lef_summary.get("height_um") or spec.estimated_height_um or (40.0 if spec.pdk == "asap7" else 80.0)

    return {
        "name": spec.name,
        "pdk": spec.pdk,
        "status": status,
        "measurement_kind": measurement_kind,
        "returncode": returncode,
        "command": cmd_used,
        "synthesis": synth_info,
        "width_um": est_w,
        "height_um": est_h,
        "lef_verified": bool(lef_summary.get("verified")),
        "lib_verified": bool(lib_summary.get("verified")),
        "lef_summary": lef_summary,
        "lib_summary": lib_summary,
        "metrics": metrics_payload,
        "artifacts": {
            "dir": str(macro_dir),
            "netlist_in": str(netlist_path),
            "sdc": str(sdc_path),
            "harden_tcl": str(tcl_path),
            "log": str(log_path) if log_path.is_file() else None,
            "odb": str(odb_path) if odb_path.is_file() else str(odb_path),
            "def": str(def_path) if def_path.is_file() else str(def_path),
            "nl_v": str(nl_path) if nl_path.is_file() else str(nl_path),
            "spef": str(spef_path) if spef_path.is_file() else str(spef_path),
            "lef": str(lef_path),
            "lib": str(lib_path),
            "metrics_json": str(metrics_path),
        },
    }


def _parse_verilog_module_ports(verilog_path: Path, module_name: str) -> list[dict[str, Any]]:
    """Parse port directions and bus widths from a Verilog module header."""
    if not verilog_path.is_file():
        return []
    text = verilog_path.read_text(encoding="utf-8", errors="replace")
    m_mod = re.search(
        rf"\bmodule\s+{re.escape(module_name)}\b(.*?)\bendmodule\b",
        text,
        re.DOTALL,
    )
    if not m_mod:
        return []
    body = m_mod.group(1)

    ports: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in re.finditer(
        r"\b(input|output|inout)\s+(?:wire\s+|reg\s+|logic\s+)?(?:signed\s+)?(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s+)?([A-Za-z_][A-Za-z0-9_]*)",
        body,
    ):
        direction = m.group(1)
        msb = int(m.group(2)) if m.group(2) is not None else None
        lsb = int(m.group(3)) if m.group(3) is not None else None
        pname = m.group(4)
        if pname in seen:
            continue
        seen.add(pname)
        width = (abs(msb - lsb) + 1) if (msb is not None and lsb is not None) else 1
        ports.append({
            "name": pname,
            "direction": direction,
            "msb": msb,
            "lsb": lsb,
            "width": width,
        })
    return ports


def generate_parent_wrapper_verilog(
    *,
    parent_design: str,
    leaf_macro_name: str,
    leaf_ports: list[dict[str, Any]],
    num_instances: int = 2,
    clock_port: str = "clk",
    sram_macros: list[dict[str, Any]] | None = None,
) -> str:
    """Emit a structural parent Verilog netlist instantiating hardened leaf macros.

    When ``num_instances >= 2`` and the leaf macro has both input and output data
    ports, chains the first non-clock output of instance ``i`` into the first
    non-clock input of instance ``i + 1`` so parent-level STA exercises real
    cross-macro boundary paths!
    """
    _validate_identifier(parent_design, "parent_design")
    _validate_identifier(leaf_macro_name, "leaf_macro_name")

    if not leaf_ports:
        leaf_ports = [
            {"name": clock_port, "direction": "input", "msb": None, "lsb": None, "width": 1},
            {"name": "data_in", "direction": "input", "msb": 7, "lsb": 0, "width": 8},
            {"name": "data_out", "direction": "output", "msb": 7, "lsb": 0, "width": 8},
        ]

    non_clk_inputs = [p for p in leaf_ports if p["direction"] == "input" and p["name"] != clock_port]
    non_clk_outputs = [p for p in leaf_ports if p["direction"] == "output"]
    chain_src = non_clk_outputs[0] if non_clk_outputs else None
    chain_dst = non_clk_inputs[0] if non_clk_inputs else None
    can_chain = num_instances >= 2 and chain_src is not None and chain_dst is not None

    parent_port_decls: list[str] = [f"  input {clock_port}"]
    wire_decls: list[str] = []
    inst_blocks: list[str] = []

    def _fmt_range(p: dict[str, Any]) -> str:
        if p["msb"] is not None and p["lsb"] is not None:
            return f"[{p['msb']}:{p['lsb']}] "
        return ""

    for idx in range(num_instances):
        conns: list[str] = []
        for p in leaf_ports:
            pname = p["name"]
            if pname == clock_port:
                conns.append(f".{pname}({clock_port})")
                continue

            if p["direction"] == "input":
                if can_chain and idx > 0 and pname == chain_dst["name"]:
                    # Connect previous macro's output to this macro's input
                    prev_wire = f"chain_link_{idx - 1}"
                    src_w = chain_src["width"]
                    dst_w = p["width"]
                    if dst_w <= src_w:
                        expr = f"{prev_wire}[{dst_w - 1}:0]" if src_w > 1 else prev_wire
                    else:
                        pad = dst_w - src_w
                        expr = f"{{{{{pad}{{1'b0}}}}, {prev_wire}}}"
                    conns.append(f".{pname}({expr})")
                else:
                    top_sig = f"m{idx}_{pname}"
                    parent_port_decls.append(f"  input {_fmt_range(p)}{top_sig}")
                    conns.append(f".{pname}({top_sig})")
            else:
                if can_chain and idx < num_instances - 1 and pname == chain_src["name"]:
                    link_wire = f"chain_link_{idx}"
                    wire_decls.append(f"  wire {_fmt_range(p)}{link_wire};")
                    conns.append(f".{pname}({link_wire})")
                else:
                    top_sig = f"m{idx}_{pname}"
                    parent_port_decls.append(f"  output {_fmt_range(p)}{top_sig}")
                    conns.append(f".{pname}({top_sig})")

        joined = ",\n    ".join(conns)
        inst_blocks.append(f"  {leaf_macro_name} u_{leaf_macro_name}_{idx} (\n    {joined}\n  );")

    # Optional SRAM macro instances in parent cluster
    for sram in sram_macros or []:
        sname = sram["macro_name"]
        addr_bits = int(sram["addr_bits"])
        width = int(sram["width"])
        count = int(sram.get("count", 1))
        for idx in range(count):
            prefix = f"sram_{sname}_{idx}"
            parent_port_decls.extend([
                f"  input {prefix}_ce",
                f"  input {prefix}_we",
                f"  input [{addr_bits - 1}:0] {prefix}_addr",
                f"  input [{width - 1}:0] {prefix}_wd",
                f"  output [{width - 1}:0] {prefix}_rd",
            ])
            inst_blocks.append(
                f"  {sname} {sname}_{idx} (\n"
                f"    .clk({clock_port}),\n"
                f"    .ce_in({prefix}_ce),\n"
                f"    .we_in({prefix}_we),\n"
                f"    .addr_in({prefix}_addr),\n"
                f"    .wd_in({prefix}_wd),\n"
                f"    .rd_out({prefix}_rd)\n"
                f"  );"
            )

    lines = [
        f"// Generated by tools/neon_hier_pnr.py — Parent Cluster Wrapper ({parent_design})",
        f"module {parent_design} (",
        ",\n".join(parent_port_decls),
        ");",
        "",
    ]
    if wire_decls:
        lines.extend(wire_decls)
        lines.append("")
    lines.append("\n\n".join(inst_blocks))
    lines.extend(["", "endmodule", ""])
    return "\n".join(lines)


def plan_parent_macro_placement(
    *,
    pdk: str,
    macro_items: list[dict[str, Any]],
    halo_um: float | None = None,
    margin_um: float | None = None,
) -> dict[str, Any]:
    """Compute overlap-free grid-snapped macro placement for parent cluster assembly."""
    spec = neon_floorplan.PDKS[pdk]
    halo = halo_um if halo_um is not None else spec.default_halo_um
    margin = margin_um if margin_um is not None else spec.default_margin_um

    def _snap(val: float, step: float) -> float:
        return round(math.ceil((val / step) - 1e-12) * step, spec.grid_decimals)

    cols = max(1, math.ceil(math.sqrt(len(macro_items))))
    rows = max(1, math.ceil(len(macro_items) / cols))
    max_w = max(float(m["width_um"]) for m in macro_items)
    max_h = max(float(m["height_um"]) for m in macro_items)

    cell_pitch_x = _snap(max_w + 2.0 * halo, spec.snap_w_um)
    cell_pitch_y = _snap(max_h + 2.0 * halo, spec.snap_h_um)
    core_x0 = _snap(margin, spec.snap_w_um)
    core_y0 = _snap(margin, spec.snap_h_um)

    placements: list[MacroInstanceSpec] = []
    for idx, item in enumerate(macro_items):
        col = idx % cols
        row = idx // cols
        px = _snap(core_x0 + halo + col * cell_pitch_x, spec.snap_w_um)
        py = _snap(core_y0 + halo + row * cell_pitch_y, spec.snap_h_um)
        placements.append(
            MacroInstanceSpec(
                macro_name=item["macro_name"],
                inst_name=item["inst_name"],
                width_um=float(item["width_um"]),
                height_um=float(item["height_um"]),
                x_um=px,
                y_um=py,
                orient="R0",
                kind=item.get("kind", "leaf_macro"),
            )
        )

    max_right = max(p.x_um + p.width_um for p in placements)
    max_top = max(p.y_um + p.height_um for p in placements)
    core_x1 = _snap(max_right + halo, spec.snap_w_um)
    core_y1 = _snap(max_top + halo, spec.snap_h_um)
    die_w = _snap(core_x1 + margin, spec.snap_w_um)
    die_h = _snap(core_y1 + margin, spec.snap_h_um)

    # Verify zero overlaps (including halo)
    overlap_count = 0
    for i in range(len(placements)):
        a = placements[i]
        for j in range(i + 1, len(placements)):
            b = placements[j]
            if (
                a.x_um < b.x_um + b.width_um
                and a.x_um + a.width_um > b.x_um
                and a.y_um < b.y_um + b.height_um
                and a.y_um + a.height_um > b.y_um
            ):
                overlap_count += 1

    return {
        "pdk": pdk,
        "site_name": spec.site_name,
        "halo_um": halo,
        "margin_um": margin,
        "die_bbox_um": [0.0, 0.0, die_w, die_h],
        "core_bbox_um": [core_x0, core_y0, core_x1, core_y1],
        "die_area_um2": round(die_w * die_h, 3),
        "core_area_um2": round((core_x1 - core_x0) * (core_y1 - core_y0), 3),
        "overlap_count": overlap_count,
        "placements": placements,
    }


def generate_place_parent_macros_tcl(
    parent_design: str,
    plan: dict[str, Any],
    pdk_views: dict[str, Any] | None = None,
) -> str:
    """Emit parent-level OpenROAD floorplan + tracks + macro placement + halo blockage Tcl."""
    die = plan["die_bbox_um"]
    core = plan["core_bbox_um"]
    halo = plan["halo_um"]
    track_cmd = (
        f"source {_tcl_quote(pdk_views['make_tracks_tcl'])}"
        if (pdk_views and pdk_views.get("make_tracks_tcl"))
        else "make_tracks"
    )
    lines = [
        f"# Generated by tools/neon_hier_pnr.py — Parent Macro Placement ({parent_design})",
        f"initialize_floorplan -die_area {{{die[0]:g} {die[1]:g} {die[2]:g} {die[3]:g}}} "
        f"-core_area {{{core[0]:g} {core[1]:g} {core[2]:g} {core[3]:g}}} "
        f"-site {plan['site_name']}",
        track_cmd,
        "",
    ]
    for p in plan["placements"]:
        lines.append(
            f"place_macro -macro_name {p.inst_name} "
            f"-location {{{p.x_um:g} {p.y_um:g}}} -orientation {p.orient}"
        )
    lines.extend([
        "",
        "# Cut standard-cell rows around placed macros with halo blockage clearance",
        f"cut_rows -halo_width_x {halo:g} -halo_width_y {halo:g}",
        "",
    ])
    return "\n".join(lines)


def generate_verify_parent_readback_tcl(
    *,
    parent_design: str,
    pdk: str,
    pdk_views: dict[str, Any],
    macro_lefs: list[Path],
    macro_libs: list[Path],
    parent_netlist: Path,
    parent_sdc: Path,
    place_macros_tcl: Path,
) -> str:
    """Emit OpenROAD/OpenSTA Tcl to verify hardened macro .lef + .lib read-back in parent."""
    lines = [
        f"# Generated by tools/neon_hier_pnr.py — Parent Macro Abstract Read-Back Verification",
        f'set design "{parent_design}"',
        "set out_dir [file dirname [file normalize [info script]]]",
        "",
        f"read_lef {_tcl_quote(pdk_views['tech_lef'])}",
        f"read_lef {_tcl_quote(pdk_views['std_lef'])}",
    ]
    for extra_lef in pdk_views.get("extra_std_lefs", []):
        lines.append(f"read_lef {_tcl_quote(extra_lef)}")
    for lef in macro_lefs:
        lines.append(f"read_lef {_tcl_quote(lef)}")

    for lib_path in pdk_views["std_libs"]:
        lines.append(f"read_liberty {_tcl_quote(lib_path)}")
    for lib in macro_libs:
        lines.append(f"read_liberty {_tcl_quote(lib)}")

    lines.extend([
        "",
        f"read_verilog {_tcl_quote(parent_netlist)}",
        "link_design $design",
        f"read_sdc [file join $out_dir {_tcl_quote(parent_sdc.name)}]",
        f"source [file join $out_dir {_tcl_quote(place_macros_tcl.name)}]",
        "",
        "# Parent-level STA across hardened macro boundaries",
        "report_design_area",
        "report_wns",
        "report_tns",
        "report_worst_slack -max -digits 3",
        "report_worst_slack -min -digits 3",
        "report_checks -path_delay max -digits 3",
        "report_checks -path_delay min -digits 3",
        'puts "NEON_PARENT_READBACK_OK $design"',
        "",
    ])
    return "\n".join(lines)


def generate_run_parent_assembly_tcl(
    *,
    parent_design: str,
    pdk: str,
    pdk_views: dict[str, Any],
    macro_lefs: list[Path],
    macro_libs: list[Path],
    parent_netlist: Path,
    parent_sdc: Path,
    place_macros_tcl: Path,
) -> str:
    """Emit Stage 2 full parent-level OpenROAD assembly Tcl (PDN, routing, STA)."""
    cfg = neon_openroad_tile.TILE_PDKS[pdk]
    lines = [
        f"# Generated by tools/neon_hier_pnr.py — Stage 2 Parent Cluster Assembly",
        f'set design "{parent_design}"',
        "set out_dir [file dirname [file normalize [info script]]]",
        "",
        "# 1. Load PDK views + hardened leaf macro abstracts + SRAM macro abstracts",
        f"read_lef {_tcl_quote(pdk_views['tech_lef'])}",
        f"read_lef {_tcl_quote(pdk_views['std_lef'])}",
    ]
    for extra_lef in pdk_views.get("extra_std_lefs", []):
        lines.append(f"read_lef {_tcl_quote(extra_lef)}")
    for lef in macro_lefs:
        lines.append(f"read_lef {_tcl_quote(lef)}")

    for lib_path in pdk_views["std_libs"]:
        lines.append(f"read_liberty {_tcl_quote(lib_path)}")
    for lib in macro_libs:
        lines.append(f"read_liberty {_tcl_quote(lib)}")

    lines.extend([
        "",
        "# 2. Read parent netlist, link design, and apply parent SDC",
        f"read_verilog {_tcl_quote(parent_netlist)}",
        "link_design $design",
        f"read_sdc [file join $out_dir {_tcl_quote(parent_sdc.name)}]",
        "",
        "# 3. Initialize parent floorplan, place hardened macros, cut halo rows, create tracks",
        f"source [file join $out_dir {_tcl_quote(place_macros_tcl.name)}]",
    ])
    if pdk_views.get("make_tracks_tcl"):
        lines.append(f"source {_tcl_quote(pdk_views['make_tracks_tcl'])}")
    else:
        lines.append("make_tracks")
    if pdk_views.get("set_rc_tcl"):
        lines.append(f"source {_tcl_quote(pdk_views['set_rc_tcl'])}")
    elif pdk == "sky130":
        lines.extend([
            "set_wire_rc -signal -layer met2",
            "set_wire_rc -clock -layer met5",
        ])

    lines.append("")
    lines.extend(
        neon_openroad_tile.generate_pdn_tcl_lines(pdk, pdk_views, include_macros=True)
    )

    lines.extend([
        "",
        "# 4. Top-level IO pin placement, glue-logic placement, CTS, and routing",
        f"set_routing_layers -signal {cfg.signal_layers} -clock {cfg.clock_layers}",
        f"set_global_routing_layer_adjustment {cfg.signal_layers} 0.25",
        f"place_pins -hor_layers {cfg.hor_layers} -ver_layers {cfg.ver_layers}",
        "global_placement -density 0.50",
        "estimate_parasitics -placement",
        "detailed_placement",
        "if {[llength [all_clocks]] > 0} {",
        f"  clock_tree_synthesis -buf_list {{{cfg.cts_buf_list}}} -root_buf {cfg.cts_root_buf}",
        "  set_propagated_clock [all_clocks]",
        "  detailed_placement",
        "  estimate_parasitics -placement",
        "  repair_timing -setup -hold",
        "  detailed_placement",
        "}",
        "check_placement",
        'global_route -guide_file [file join $out_dir "parent_route.guide"]',
        "estimate_parasitics -global_routing",
        'detailed_route -output_drc [file join $out_dir "parent_drc.rpt"]',
        "global_connect",
        "",
        "# 5. Parent-level OpenRCX parasitic extraction and cross-macro STA",
    ])
    if pdk_views.get("rcx_rules"):
        lines.append(f"extract_parasitics -ext_model_file {_tcl_quote(pdk_views['rcx_rules'])}")
    else:
        lines.append("extract_parasitics")
    lines.extend([
        'write_spef [file join $out_dir "${design}.spef"]',
        'read_spef [file join $out_dir "${design}.spef"]',
        "report_design_area",
        "report_wns",
        "report_tns",
        "report_worst_slack -max -digits 3",
        "report_worst_slack -min -digits 3",
        "report_checks -path_delay max -digits 3",
        "report_checks -path_delay min -digits 3",
        'write_db [file join $out_dir "${design}.odb"]',
        'write_def [file join $out_dir "${design}.def"]',
        'puts "NEON_PARENT_ASSEMBLY_DONE $design"',
        "",
    ])
    return "\n".join(lines)


def assemble_parent(
    *,
    parent_design: str,
    pdk: str,
    clock_period_ns: float,
    leaf_results: list[dict[str, Any]],
    out_dir: str | Path,
    clock_port: str = "clk",
    num_instances_per_leaf: int = 2,
    sram_macros: list[SramSpec] | None = None,
    parent_netlist: Path | None = None,
    halo_um: float | None = None,
    margin_um: float | None = None,
    execute_readback: bool = False,
    execute_full_pnr: bool = False,
    openroad_cmd: str | None = None,
    threads: int = 4,
    timeout_sec: int = 600,
) -> dict[str, Any]:
    """Stage 2: Generate parent cluster assembly Tcl and optionally execute read-back / full PnR."""
    _validate_identifier(parent_design, "parent_design")
    if pdk not in neon_openroad_tile.TILE_PDKS:
        raise ValueError(f"Unsupported pdk {pdk!r}")
    if not leaf_results:
        raise ValueError("leaf_results must contain at least one leaf macro")

    parent_dir = Path(out_dir)
    parent_dir.mkdir(parents=True, exist_ok=True)
    pdk_views = neon_openroad_tile.resolve_pdk_views(pdk)

    # Optional parent-level SRAM macros
    sram_summaries: list[dict[str, Any]] = []
    macro_lefs: list[Path] = []
    macro_libs: list[Path] = []
    macro_items: list[dict[str, Any]] = []

    for leaf in leaf_results:
        macro_lefs.append(Path(leaf["artifacts"]["lef"]).resolve())
        macro_libs.append(Path(leaf["artifacts"]["lib"]).resolve())
        for idx in range(num_instances_per_leaf):
            macro_items.append({
                "macro_name": leaf["name"],
                "inst_name": f"u_{leaf['name']}_{idx}",
                "width_um": float(leaf["width_um"]),
                "height_um": float(leaf["height_um"]),
                "kind": "leaf_macro",
            })

    for sram in sram_macros or []:
        sram_res = neon_sram_macro.generate_macro(
            name=sram.name,
            depth=sram.depth,
            width=sram.width,
            pdk=pdk,
            ports=sram.ports,
            out_dir=parent_dir / "sram",
        )
        sram_entry = {**sram_res, "count": sram.count}
        sram_summaries.append(sram_entry)
        macro_lefs.append(Path(sram_res["files"]["lef"]).resolve())
        macro_libs.append(Path(sram_res["files"]["lib"]).resolve())
        for idx in range(sram.count):
            macro_items.append({
                "macro_name": sram.name,
                "inst_name": f"{sram.name}_{idx}",
                "width_um": float(sram_res["width_um"]),
                "height_um": float(sram_res["height_um"]),
                "kind": "sram_macro",
            })

    # Generate or resolve parent structural Verilog netlist
    if parent_netlist is not None:
        resolved_parent_netlist = Path(parent_netlist).resolve()
    else:
        primary_leaf = leaf_results[0]
        leaf_nl = Path(primary_leaf["artifacts"]["nl_v"])
        if not leaf_nl.is_file():
            leaf_nl = Path(primary_leaf["artifacts"]["netlist_in"])
        leaf_ports = _parse_verilog_module_ports(leaf_nl, primary_leaf["name"])
        resolved_parent_netlist = (parent_dir / f"{parent_design}.v").resolve()
        resolved_parent_netlist.write_text(
            generate_parent_wrapper_verilog(
                parent_design=parent_design,
                leaf_macro_name=primary_leaf["name"],
                leaf_ports=leaf_ports,
                num_instances=num_instances_per_leaf,
                clock_port=clock_port,
                sram_macros=sram_summaries,
            ),
            encoding="utf-8",
        )

    plan = plan_parent_macro_placement(
        pdk=pdk,
        macro_items=macro_items,
        halo_um=halo_um,
        margin_um=margin_um,
    )

    place_tcl_path = parent_dir / "place_parent_macros.tcl"
    place_tcl_path.write_text(
        generate_place_parent_macros_tcl(parent_design, plan, pdk_views=pdk_views),
        encoding="utf-8",
    )

    parent_sdc_path = parent_dir / "parent.sdc"
    parent_sdc_path.write_text(
        generate_macro_sdc(
            design=parent_design,
            pdk=pdk,
            clock_period_ns=clock_period_ns,
            clock_port=clock_port,
        ),
        encoding="utf-8",
    )

    readback_tcl_path = parent_dir / "verify_parent_readback.tcl"
    readback_tcl_path.write_text(
        generate_verify_parent_readback_tcl(
            parent_design=parent_design,
            pdk=pdk,
            pdk_views=pdk_views,
            macro_lefs=macro_lefs,
            macro_libs=macro_libs,
            parent_netlist=resolved_parent_netlist,
            parent_sdc=parent_sdc_path,
            place_macros_tcl=place_tcl_path,
        ),
        encoding="utf-8",
    )

    assembly_tcl_path = parent_dir / "run_parent_assembly.tcl"
    assembly_tcl_path.write_text(
        generate_run_parent_assembly_tcl(
            parent_design=parent_design,
            pdk=pdk,
            pdk_views=pdk_views,
            macro_lefs=macro_lefs,
            macro_libs=macro_libs,
            parent_netlist=resolved_parent_netlist,
            parent_sdc=parent_sdc_path,
            place_macros_tcl=place_tcl_path,
        ),
        encoding="utf-8",
    )

    readback_verified = False
    readback_rc: int | None = None
    readback_log_path = parent_dir / "parent_readback.log"
    readback_metrics: dict[str, Any] = {}
    cross_macro_paths_checked = False

    full_pnr_verified = False
    full_pnr_rc: int | None = None
    full_pnr_log_path = parent_dir / "parent_assembly.log"
    full_pnr_metrics: dict[str, Any] = {}
    status = "dry_run"

    or_cmd = resolve_openroad_command(openroad_cmd) if (execute_readback or execute_full_pnr) else None

    if execute_readback:
        if or_cmd is None:
            status = "openroad_not_found"
        else:
            proc = subprocess.run(
                [*or_cmd, "-no_init", "-exit", "-threads", str(threads), str(readback_tcl_path.resolve())],
                cwd=str(parent_dir.resolve()),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            readback_rc = proc.returncode
            combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            readback_log_path.write_text(combined, encoding="utf-8")
            readback_metrics = parse_openroad_log_metrics(combined)
            readback_verified = (
                proc.returncode == 0
                and f"NEON_PARENT_READBACK_OK {parent_design}" in combined
                and "[ERROR" not in combined
            )
            cross_macro_paths_checked = "Startpoint:" in combined and "Endpoint:" in combined
            status = "readback_verified" if readback_verified else "readback_failed"

    if execute_full_pnr and or_cmd is not None:
        proc = subprocess.run(
            [*or_cmd, "-no_init", "-exit", "-threads", str(threads), str(assembly_tcl_path.resolve())],
            cwd=str(parent_dir.resolve()),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        full_pnr_rc = proc.returncode
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        full_pnr_log_path.write_text(combined, encoding="utf-8")
        full_pnr_metrics = parse_openroad_log_metrics(combined, parent_dir / "parent_drc.rpt")
        full_pnr_verified = (
            proc.returncode == 0
            and f"NEON_PARENT_ASSEMBLY_DONE {parent_design}" in combined
            and (parent_dir / f"{parent_design}.odb").is_file()
        )
        if full_pnr_verified:
            cross_macro_paths_checked = cross_macro_paths_checked or (
                "Startpoint:" in combined and "Endpoint:" in combined
            )
            status = "assembled"
        elif status != "readback_failed":
            status = "assembly_failed"

    active_metrics = full_pnr_metrics if full_pnr_verified else readback_metrics
    all_leaves_extracted = all(
        lr.get("measurement_kind") == "post_route_extracted" for lr in leaf_results
    )
    if full_pnr_verified and all_leaves_extracted:
        parent_measurement_kind = "post_route_extracted"
    elif readback_verified and all_leaves_extracted:
        parent_measurement_kind = "post_route_extracted"
    else:
        parent_measurement_kind = "pre_route_estimate"

    return {
        "parent_design": parent_design,
        "pdk": pdk,
        "status": status,
        "measurement_kind": parent_measurement_kind,
        "readback_verified": readback_verified,
        "readback_returncode": readback_rc,
        "full_pnr_verified": full_pnr_verified,
        "full_pnr_returncode": full_pnr_rc,
        "cross_macro_paths_checked": cross_macro_paths_checked,
        "macro_count": len(plan["placements"]),
        "overlap_count": plan["overlap_count"],
        "die_bbox_um": plan["die_bbox_um"],
        "core_bbox_um": plan["core_bbox_um"],
        "die_area_um2": plan["die_area_um2"],
        "core_area_um2": plan["core_area_um2"],
        "halo_um": plan["halo_um"],
        "wns_ns": active_metrics.get("wns_ns"),
        "tns_ns": active_metrics.get("tns_ns"),
        "setup_ws_ns": active_metrics.get("setup_ws_ns"),
        "hold_ws_ns": active_metrics.get("hold_ws_ns"),
        "drc_errors": active_metrics.get("drc_errors"),
        "placements": [
            {
                "macro_name": p.macro_name,
                "inst_name": p.inst_name,
                "x_um": p.x_um,
                "y_um": p.y_um,
                "width_um": p.width_um,
                "height_um": p.height_um,
                "orient": p.orient,
                "kind": p.kind,
            }
            for p in plan["placements"]
        ],
        "artifacts": {
            "dir": str(parent_dir),
            "parent_netlist": str(resolved_parent_netlist),
            "parent_sdc": str(parent_sdc_path),
            "place_parent_macros_tcl": str(place_tcl_path),
            "verify_parent_readback_tcl": str(readback_tcl_path),
            "run_parent_assembly_tcl": str(assembly_tcl_path),
            "readback_log": str(readback_log_path) if readback_log_path.is_file() else None,
            "assembly_log": str(full_pnr_log_path) if full_pnr_log_path.is_file() else None,
        },
    }


def run_hierarchical_pnr(
    *,
    leaf_specs: list[LeafBlockSpec],
    parent_design: str,
    out_dir: str | Path,
    clock_period_ns: float | None = None,
    clock_port: str = "clk",
    num_instances_per_leaf: int = 2,
    sram_macros: list[SramSpec] | None = None,
    parent_netlist: Path | None = None,
    halo_um: float | None = None,
    margin_um: float | None = None,
    execute: bool = False,
    parent_mode: str = "readback",
    openroad_cmd: str | None = None,
    threads: int = 4,
    timeout_sec: int = 600,
) -> dict[str, Any]:
    """Run full bottom-up Stage 1 (Leaf Macro Hardening) + Stage 2 (Parent Assembly)."""
    if not leaf_specs:
        raise ValueError("leaf_specs must be non-empty")
    pdk = leaf_specs[0].pdk
    for spec in leaf_specs:
        if spec.pdk != pdk:
            raise ValueError("All leaf_specs in a hierarchy must share the same PDK")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    leaf_results: list[dict[str, Any]] = []
    for spec in leaf_specs:
        leaf_res = harden_leaf_macro(
            spec,
            out_dir=root / "macros" / spec.name,
            execute=execute,
            openroad_cmd=openroad_cmd,
            threads=threads,
            timeout_sec=timeout_sec,
        )
        leaf_results.append(leaf_res)

    parent_period = clock_period_ns or max(s.clock_period_ns for s in leaf_specs)
    do_readback = execute and parent_mode in ("readback", "full")
    do_full_parent = execute and parent_mode == "full"

    parent_res = assemble_parent(
        parent_design=parent_design,
        pdk=pdk,
        clock_period_ns=parent_period,
        leaf_results=leaf_results,
        out_dir=root / "parent",
        clock_port=clock_port,
        num_instances_per_leaf=num_instances_per_leaf,
        sram_macros=sram_macros,
        parent_netlist=parent_netlist,
        halo_um=halo_um,
        margin_um=margin_um,
        execute_readback=do_readback,
        execute_full_pnr=do_full_parent,
        openroad_cmd=openroad_cmd,
        threads=threads,
        timeout_sec=timeout_sec,
    )

    all_leaves_verified = all(
        lr["lef_verified"] and lr["lib_verified"] and lr["measurement_kind"] == "post_route_extracted"
        for lr in leaf_results
    )
    overall_measurement_kind = (
        "post_route_extracted"
        if (all_leaves_verified and parent_res["measurement_kind"] == "post_route_extracted")
        else "pre_route_estimate"
    )

    report_path = root / "hier_pnr_report.json"
    report: dict[str, Any] = {
        "model_kind": "hierarchical_pnr",
        "measurement_kind": overall_measurement_kind,
        "pdk": pdk,
        "parent_design": parent_design,
        "execute": execute,
        "parent_mode": parent_mode,
        "leaf_macros_verified": all_leaves_verified,
        "leaf_macros": leaf_results,
        "parent_assembly": parent_res,
        "artifacts": {
            "report_json": str(report_path),
            "macros_dir": str(root / "macros"),
            "parent_dir": str(root / "parent"),
        },
    }
    _write_json(report_path, report)
    return report


def spec_from_preset(
    preset_name: str,
    *,
    pdk: str | None = None,
    clock_period_ns: float | None = None,
    netlist: Path | None = None,
    rtl_files: list[Path] | None = None,
    utilization: float = 35.0,
) -> LeafBlockSpec:
    """Create a LeafBlockSpec from a built-in NeonSilicon block preset."""
    if preset_name not in BLOCK_PRESETS:
        raise ValueError(
            f"Unknown preset {preset_name!r}; available: {sorted(BLOCK_PRESETS)}"
        )
    preset = BLOCK_PRESETS[preset_name]
    resolved_pdk = pdk or preset.default_pdk
    resolved_period = clock_period_ns or preset.default_clock_period_ns
    resolved_netlist = netlist
    if resolved_netlist is None and preset.default_netlist and resolved_pdk == preset.default_pdk:
        cand = _REPO_ROOT / preset.default_netlist
        if cand.is_file():
            resolved_netlist = cand
    resolved_rtl = (
        tuple(rtl_files)
        if rtl_files
        else tuple(_REPO_ROOT / rel for rel in preset.rtl_files)
    )
    return LeafBlockSpec(
        name=preset.name,
        pdk=resolved_pdk,
        clock_period_ns=resolved_period,
        clock_port=preset.clock_port,
        netlist=resolved_netlist,
        rtl_files=resolved_rtl,
        utilization=utilization,
        estimated_width_um=preset.estimated_width_um,
        estimated_height_um=preset.estimated_height_um,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bottom-up hierarchical macro hardening & cluster assembly orchestrator (Phase C2)."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(BLOCK_PRESETS),
        default=None,
        help="Built-in NeonSilicon leaf block preset.",
    )
    parser.add_argument("--design", default=None, help="Leaf block module name (if not using --preset).")
    parser.add_argument("--parent-design", default=None, help="Parent cluster module name.")
    parser.add_argument(
        "--pdk",
        choices=sorted(neon_openroad_tile.TILE_PDKS),
        default=None,
        help="Target PDK (asap7 or sky130).",
    )
    parser.add_argument("--clock-period-ns", type=float, default=None, help="Clock period in ns.")
    parser.add_argument("--clock-port", default="clk", help="Clock port name (default: clk).")
    parser.add_argument("--netlist", type=Path, default=None, help="Pre-synthesized leaf Verilog netlist.")
    parser.add_argument("--rtl", type=Path, nargs="*", default=None, help="RTL SystemVerilog/Verilog files.")
    parser.add_argument("--utilization", type=float, default=35.0, help="Leaf floorplan utilization %%.")
    parser.add_argument("--num-instances", type=int, default=2, help="Number of leaf macro instances in parent.")
    parser.add_argument("--sram-depth", type=int, default=None, help="Optional parent SRAM macro depth.")
    parser.add_argument("--sram-width", type=int, default=None, help="Optional parent SRAM macro width.")
    parser.add_argument("--sram-count", type=int, default=1, help="Optional parent SRAM macro count.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory (e.g. build/hier_pnr/...).")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute Yosys/OpenROAD macro hardening and parent verification/assembly.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate scripts and pre-route hierarchy report without executing OpenROAD.",
    )
    parser.add_argument(
        "--parent-mode",
        choices=("readback", "full"),
        default="readback",
        help="Parent verification mode when --execute is set (default: readback).",
    )
    parser.add_argument("--openroad-cmd", default=None, help="Override OpenROAD command (e.g. 'asic/librelane.sh openroad').")
    parser.add_argument("--threads", type=int, default=4, help="OpenROAD thread count.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.preset:
        leaf_spec = spec_from_preset(
            args.preset,
            pdk=args.pdk,
            clock_period_ns=args.clock_period_ns,
            netlist=args.netlist,
            rtl_files=args.rtl,
            utilization=args.utilization,
        )
    else:
        if not args.design or not args.pdk or args.clock_period_ns is None:
            parser.error("Provide --preset or all of --design, --pdk, and --clock-period-ns")
        leaf_spec = LeafBlockSpec(
            name=args.design,
            pdk=args.pdk,
            clock_period_ns=args.clock_period_ns,
            clock_port=args.clock_port,
            netlist=args.netlist,
            rtl_files=tuple(args.rtl or ()),
            utilization=args.utilization,
        )

    parent_design = args.parent_design or f"{leaf_spec.name}_cluster_top"
    sram_macros: list[SramSpec] = []
    if args.sram_depth and args.sram_width:
        sram_macros.append(
            SramSpec(
                name=f"{parent_design}_sram_{args.sram_depth}x{args.sram_width}",
                depth=args.sram_depth,
                width=args.sram_width,
                count=args.sram_count,
            )
        )

    do_execute = bool(args.execute and not args.dry_run)
    try:
        report = run_hierarchical_pnr(
            leaf_specs=[leaf_spec],
            parent_design=parent_design,
            out_dir=args.out_dir,
            clock_period_ns=leaf_spec.clock_period_ns,
            clock_port=leaf_spec.clock_port,
            num_instances_per_leaf=args.num_instances,
            sram_macros=sram_macros or None,
            execute=do_execute,
            parent_mode=args.parent_mode,
            openroad_cmd=args.openroad_cmd,
            threads=args.threads,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
