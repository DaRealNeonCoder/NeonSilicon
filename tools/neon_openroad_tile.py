#!/usr/bin/env python3
"""Automated OpenROAD tile physical-design script & report runner.

Rank 4 physical-design orchestrator connecting:
  1. neon_sram_macro  -> calibrated SRAM macro .lef, .lib, .sv + sram_macro.json
  2. neon_floorplan   -> overlap-free place_macros.tcl + floorplan.json
  3. OpenROAD scripts -> tile.sdc, run_tile_pnr.tcl, check_views.tcl, stub .v
  4. neon_pnr_report  -> pnr_report_bundle.json + pnr_dashboard.html
  5. Live OpenROAD    -> optional view-load validation (`openroad -exit check_views.tcl`)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

try:
    from tools import neon_floorplan, neon_pnr_report, neon_sram_macro
except ImportError:
    import neon_floorplan  # type: ignore[no-redef]
    import neon_pnr_report  # type: ignore[no-redef]
    import neon_sram_macro  # type: ignore[no-redef]


_VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class TilePdkConfig:
    """OpenROAD PDK driver defaults for a target technology."""

    name: str
    site_name: str
    hor_layers: str
    ver_layers: str
    signal_layers: str
    clock_layers: str
    cts_buf_list: str
    cts_root_buf: str
    default_io_delay_ns: float
    default_slew_ns: float
    default_load_unit_val: float
    default_tech_lef: str
    default_std_lef: str
    default_std_libs: tuple[str, ...]


TILE_PDKS: dict[str, TilePdkConfig] = {
    "asap7": TilePdkConfig(
        name="asap7",
        site_name="asap7sc7p5t",
        hor_layers="M4",
        ver_layers="M5",
        signal_layers="M2-M7",
        clock_layers="M4-M7",
        cts_buf_list="BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R",
        cts_root_buf="BUFx8_ASAP7_75t_R",
        default_io_delay_ns=0.10,
        default_slew_ns=0.02,
        default_load_unit_val=2.0,
        default_tech_lef="asap7_tech_1x_201209.lef",
        default_std_lef="asap7sc7p5t_28_R_1x_220121a.lef",
        default_std_libs=(
            "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
            "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
            "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
        ),
    ),
    "sky130": TilePdkConfig(
        name="sky130",
        site_name="unithd",
        hor_layers="met3",
        ver_layers="met2",
        signal_layers="met1-met5",
        clock_layers="met3-met5",
        cts_buf_list="sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8",
        cts_root_buf="sky130_fd_sc_hd__clkbuf_8",
        default_io_delay_ns=1.00,
        default_slew_ns=0.05,
        default_load_unit_val=0.02,
        default_tech_lef="sky130_fd_sc_hd__nom.tlef",
        default_std_lef="sky130_fd_sc_hd.lef",
        default_std_libs=("sky130_fd_sc_hd__tt_025C_1v80.lib",),
    ),
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _tcl_quote(value: str | Path) -> str:
    """Format a filesystem path cleanly for Tcl double-quoted strings."""
    text = str(value).replace("\\", "/")
    text = text.replace('"', '\\"').replace("$", "\\$").replace("[", "\\[")
    return f'"{text}"'


def validate_tile_inputs(
    design: str,
    pdk: str,
    num_macros: int,
    macro_depth: int,
    macro_width: int,
    compute_area_um2: float,
    clock_period_ns: float,
    ports: int = 1,
) -> TilePdkConfig:
    """Validate tile PnR inputs and return the PDK configuration."""
    if not design or not _VALID_NAME_RE.match(design):
        raise ValueError(
            f"Invalid design {design!r}: must be a non-empty Verilog identifier"
        )
    if pdk not in TILE_PDKS:
        raise ValueError(f"Unsupported pdk {pdk!r}; expected one of {sorted(TILE_PDKS)}")
    for label, val in (
        ("num_macros", num_macros),
        ("macro_depth", macro_depth),
        ("macro_width", macro_width),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{label} must be an integer >= 1, got {val!r}")
    for label, val in (
        ("compute_area_um2", compute_area_um2),
        ("clock_period_ns", clock_period_ns),
    ):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{label} must be a finite value > 0, got {val!r}")
    if ports not in (1, 2):
        raise ValueError(f"ports must be 1 or 2, got {ports!r}")
    return TILE_PDKS[pdk]


def find_openroad() -> str | None:
    """Locate the OpenROAD binary via OPENROAD env var, PATH, or Nix store."""
    env_road = os.environ.get("OPENROAD")
    if env_road is not None:
        cleaned = env_road.strip()
        if not cleaned:
            return None
        if os.path.isfile(cleaned) and os.access(cleaned, os.X_OK):
            return cleaned
        return None

    on_path = shutil.which("openroad")
    if on_path:
        return on_path

    nix_store = Path("/nix/store")
    if nix_store.is_dir():
        candidates = sorted(nix_store.glob("*-openroad-????-??-??/bin/openroad"), reverse=True)
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def _first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def resolve_pdk_views(pdk: str) -> dict[str, Any]:
    """Discover installed PDK LEF/Liberty/Tcl views, or return clean fallbacks."""
    cfg = TILE_PDKS[pdk]
    if pdk == "asap7":
        search_dirs: list[Path] = []
        for env_key in ("ASAP7_DIR", "PLATFORM"):
            val = os.environ.get(env_key)
            if val:
                search_dirs.append(Path(val))
        cache_root = Path.home() / ".cache" / "neonsilicon"
        if cache_root.is_dir():
            search_dirs.extend(sorted(cache_root.glob("asap7-*")))

        tech_lef = None
        std_lef = None
        std_libs: list[Path] = []
        make_tracks = None
        set_rc = None
        rcx_rules = None

        for base in search_dirs:
            if not base.is_dir():
                continue
            if tech_lef is None:
                tech_lef = _first_existing(sorted(base.glob("asap7_tech_1x_*.lef")))
            if std_lef is None:
                std_lef = _first_existing(sorted(base.glob("asap7sc7p5t_*_R_*.lef")))
            if not std_libs:
                found_libs = sorted(base.glob("asap7sc7p5t_*_RVT_TT_nldm_*.lib"))
                if found_libs:
                    std_libs = found_libs
            if make_tracks is None:
                cand = base / "make_tracks.tcl"
                if cand.is_file():
                    make_tracks = cand
            if set_rc is None:
                cand = base / "setRC.tcl"
                if cand.is_file():
                    set_rc = cand
            if rcx_rules is None:
                cand = base / "rcx_patterns.rules"
                if cand.is_file():
                    rcx_rules = cand

        found = tech_lef is not None and std_lef is not None and len(std_libs) > 0
        fallback_root = Path(f"$PLATFORM/{pdk}")
        return {
            "found": found,
            "tech_lef": str(tech_lef or (fallback_root / cfg.default_tech_lef)),
            "std_lef": str(std_lef or (fallback_root / cfg.default_std_lef)),
            "std_libs": [str(p) for p in std_libs] if std_libs else [str(fallback_root / lib) for lib in cfg.default_std_libs],
            "make_tracks_tcl": str(make_tracks) if make_tracks else None,
            "set_rc_tcl": str(set_rc) if set_rc else None,
            "rcx_rules": str(rcx_rules) if rcx_rules else None,
            "tech_lef_exists": tech_lef is not None,
            "std_lef_exists": std_lef is not None,
            "std_libs_exist": len(std_libs) > 0,
        }

    # sky130
    roots: list[Path] = []
    for env_key in ("SKY130_DIR", "PDK_ROOT"):
        val = os.environ.get(env_key)
        if val:
            roots.append(Path(val))
    roots.extend([
        Path.home() / "tools" / "pdk",
        Path("/home/zybros/tools/pdk"),
        Path.home() / ".ciel" / "ciel" / "sky130",
        Path("/opt/pdk"),
    ])

    hd_dirs: list[Path] = []
    for root in roots:
        hd_dirs.extend([
            root / "sky130A" / "libs.ref" / "sky130_fd_sc_hd",
            root / "libs.ref" / "sky130_fd_sc_hd",
            root,
        ])

    tech_lef = None
    std_lef = None
    std_libs = []
    for hd in hd_dirs:
        if not hd.is_dir():
            continue
        if tech_lef is None:
            tech_cands = [hd / "techlef" / cfg.default_tech_lef]
            if (hd / "techlef").is_dir():
                tech_cands.extend(sorted((hd / "techlef").glob("*.tlef")))
            tech_lef = _first_existing(tech_cands)
        if std_lef is None:
            std_cands = [hd / "lef" / cfg.default_std_lef]
            if (hd / "lef").is_dir():
                std_cands.extend(sorted((hd / "lef").glob("sky130_fd_sc_hd*.lef")))
            std_lef = _first_existing(std_cands)
        if not std_libs:
            lib_cands = [hd / "lib" / cfg.default_std_libs[0]]
            if (hd / "lib").is_dir():
                lib_cands.extend(sorted((hd / "lib").glob("*__tt_025C_1v80.lib")))
            tt_lib = _first_existing(lib_cands)
            if tt_lib is not None:
                std_libs = [tt_lib]

    found = tech_lef is not None and std_lef is not None and len(std_libs) > 0
    fallback_hd = Path("$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd")
    return {
        "found": found,
        "tech_lef": str(tech_lef or (fallback_hd / "techlef" / cfg.default_tech_lef)),
        "std_lef": str(std_lef or (fallback_hd / "lef" / cfg.default_std_lef)),
        "std_libs": [str(p) for p in std_libs] if std_libs else [str(fallback_hd / "lib" / cfg.default_std_libs[0])],
        "make_tracks_tcl": None,
        "set_rc_tcl": None,
        "rcx_rules": None,
        "tech_lef_exists": tech_lef is not None,
        "std_lef_exists": std_lef is not None,
        "std_libs_exist": len(std_libs) > 0,
    }


def generate_stub_netlist(
    design: str,
    macro_name: str,
    num_macros: int,
    addr_bits: int,
    width: int,
    ports: int = 1,
) -> str:
    """Emit a structural Verilog-2001 tile netlist instantiating all SRAM macros."""
    port_decls = [
        "  input clk",
        "  input ce_in",
        "  input we_in",
        f"  input [{addr_bits - 1}:0] addr_in",
        f"  input [{width - 1}:0] wd_in",
    ]
    if ports == 2:
        port_decls.extend([
            "  input clk_b",
            "  input ce_b_in",
            "  input we_b_in",
            f"  input [{addr_bits - 1}:0] addr_b_in",
            f"  input [{width - 1}:0] wd_b_in",
        ])
    for idx in range(num_macros):
        port_decls.append(f"  output [{width - 1}:0] rd_out_{idx}")
        if ports == 2:
            port_decls.append(f"  output [{width - 1}:0] rd_b_out_{idx}")

    inst_blocks: list[str] = []
    for idx in range(num_macros):
        conns = [
            ".clk(clk)",
            ".ce_in(ce_in)",
            ".we_in(we_in)",
            ".addr_in(addr_in)",
            ".wd_in(wd_in)",
            f".rd_out(rd_out_{idx})",
        ]
        if ports == 2:
            conns.extend([
                ".clk_b(clk_b)",
                ".ce_b_in(ce_b_in)",
                ".we_b_in(we_b_in)",
                ".addr_b_in(addr_b_in)",
                ".wd_b_in(wd_b_in)",
                f".rd_b_out(rd_b_out_{idx})",
            ])
        joined = ",\n    ".join(conns)
        inst_blocks.append(f"  {macro_name} {macro_name}_{idx} (\n    {joined}\n  );")

    lines = [
        f"// Generated by tools/neon_openroad_tile.py (design: {design}, macros: {num_macros}x {macro_name})",
        f"module {design} (",
        ",\n".join(port_decls),
        ");",
        "",
        "\n".join(inst_blocks),
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def generate_sdc(
    design: str,
    pdk: str,
    clock_period_ns: float,
    ports: int = 1,
) -> str:
    """Generate an OpenSTA/OpenROAD-compatible SDC constraint file."""
    cfg = TILE_PDKS[pdk]
    io_delay = min(cfg.default_io_delay_ns, 0.20 * clock_period_ns)
    slew = min(cfg.default_slew_ns, 0.05 * clock_period_ns)
    period_str = f"{clock_period_ns:.6g}"

    lines = [
        f"# Generated by tools/neon_openroad_tile.py (pdk: {pdk}, design: {design})",
        "set_units -time ns",
        f"create_clock -name clk -period {period_str} [get_ports clk]",
        f"set_input_delay -clock clk {io_delay:.4g} [all_inputs -no_clock]",
        f"set_output_delay -clock clk {io_delay:.4g} [all_outputs]",
    ]
    if ports == 2:
        lines.extend([
            f"create_clock -name clk_b -period {period_str} [get_ports clk_b]",
            f"set_input_delay -clock clk_b -add_delay {io_delay:.4g} [all_inputs -no_clock]",
            f"set_output_delay -clock clk_b -add_delay {io_delay:.4g} [all_outputs]",
        ])
    lines.extend([
        f"set_input_transition {slew:.4g} [all_inputs -no_clock]",
        f"set_load {cfg.default_load_unit_val:.4g} [all_outputs]",
        "",
    ])
    return "\n".join(lines)


def generate_check_views_tcl(
    macro_lef: Path,
    macro_lib: Path,
    pdk_views: dict[str, Any],
) -> str:
    """Emit minimal OpenROAD Tcl script to validate LEF + Liberty view loading."""
    lines = [
        "# Generated by tools/neon_openroad_tile.py — view-load verification",
    ]
    if pdk_views.get("tech_lef_exists"):
        lines.append(f"read_lef {_tcl_quote(pdk_views['tech_lef'])}")
    if pdk_views.get("std_lef_exists"):
        lines.append(f"read_lef {_tcl_quote(pdk_views['std_lef'])}")
    lines.append(f"read_lef {_tcl_quote(macro_lef)}")

    if pdk_views.get("std_libs_exist"):
        for lib_path in pdk_views["std_libs"]:
            lines.append(f"read_liberty {_tcl_quote(lib_path)}")
    lines.append(f"read_liberty {_tcl_quote(macro_lib)}")
    lines.append('puts "NEON_VIEWS_OK"')
    lines.append("")
    return "\n".join(lines)


def generate_run_tile_pnr_tcl(
    design: str,
    pdk: str,
    macro_lef: Path,
    macro_lib: Path,
    netlist_path: Path,
    place_macros_tcl: Path,
    sdc_path: Path,
    clock_period_ns: float,
    pdk_views: dict[str, Any],
) -> str:
    """Emit a complete, ready-to-run OpenROAD PnR + STA Tcl driver."""
    cfg = TILE_PDKS[pdk]
    period_str = f"{clock_period_ns:.6g}"

    lines = [
        f"# Generated by tools/neon_openroad_tile.py (design: {design}, pdk: {pdk})",
        "set out_dir [file dirname [file normalize [info script]]]",
        f'set design "{design}"',
        "",
        "# 1. Load PDK technology/stdcell views and generated SRAM macro views",
        f"read_lef {_tcl_quote(pdk_views['tech_lef'])}",
        f"read_lef {_tcl_quote(pdk_views['std_lef'])}",
        f"read_lef [file join $out_dir {_tcl_quote(macro_lef.name)}]",
    ]
    for lib_path in pdk_views["std_libs"]:
        lines.append(f"read_liberty {_tcl_quote(lib_path)}")
    lines.extend([
        f"read_liberty [file join $out_dir {_tcl_quote(macro_lib.name)}]",
        "",
        "# 2. Read design netlist and link top module",
        f"read_verilog {_tcl_quote(netlist_path)}",
        "link_design $design",
        "",
        "# 3. Initialize floorplan, create routing tracks, and place SRAM macros",
    ])

    if pdk_views.get("make_tracks_tcl"):
        track_cmd = f"source {_tcl_quote(pdk_views['make_tracks_tcl'])}"
    else:
        track_cmd = "make_tracks"

    lines.extend([
        "proc _neon_after_init_fp {cmd code res op} {",
        "  if {$code == 0} {",
        f"    {track_cmd}",
        "  }",
        "}",
        "trace add execution initialize_floorplan leave _neon_after_init_fp",
        f"source [file join $out_dir {_tcl_quote(place_macros_tcl.name)}]",
        "trace remove execution initialize_floorplan leave _neon_after_init_fp",
    ])

    if pdk_views.get("set_rc_tcl"):
        lines.append(f"source {_tcl_quote(pdk_views['set_rc_tcl'])}")

    lines.extend([
        "",
        "# 4. Apply timing constraints (SDC)",
        f"read_sdc [file join $out_dir {_tcl_quote(sdc_path.name)}]",
        "if {[llength [all_clocks]] == 0} {",
        f"  create_clock -name clk -period {period_str} [get_ports clk]",
        "}",
        "",
        "# 5. Placement, clock tree synthesis, and routing",
        f"set_routing_layers -signal {cfg.signal_layers} -clock {cfg.clock_layers}",
        f"set_global_routing_layer_adjustment {cfg.signal_layers} 0.25",
        f"place_pins -hor_layers {cfg.hor_layers} -ver_layers {cfg.ver_layers}",
        "global_placement -density 0.55",
        "estimate_parasitics -placement",
        "detailed_placement",
        f"clock_tree_synthesis -buf_list {{{cfg.cts_buf_list}}} -root_buf {cfg.cts_root_buf}",
        "set_propagated_clock [all_clocks]",
        "detailed_placement",
        "check_placement",
        'global_route -guide_file [file join $out_dir "route.guide"]',
        "estimate_parasitics -global_routing",
        'detailed_route -output_drc [file join $out_dir "drc.rpt"]',
        "",
        "# 6. Signoff timing & area reports",
        "report_design_area",
        "report_wns",
        "report_tns",
        "report_checks -path_delay max -digits 3",
        "report_checks -path_delay min -digits 3",
        'write_db [file join $out_dir "routed.odb"]',
        'write_def [file join $out_dir "routed.def"]',
        'puts "NEON_TILE_PNR_DONE $design"',
        "",
    ])
    return "\n".join(lines)


def verify_openroad_views(
    openroad_bin: str,
    check_views_tcl: Path,
    log_path: Path,
    require_clean_layers: bool,
    timeout_sec: int = 60,
) -> tuple[bool, int]:
    """Run `openroad -exit <check_views_tcl>` and validate clean LEF+Lib loading."""
    proc = subprocess.run(
        [openroad_bin, "-exit", str(check_views_tcl)],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    log_path.write_text(combined, encoding="utf-8")

    ok = (
        proc.returncode == 0
        and "NEON_VIEWS_OK" in combined
        and "[ERROR" not in combined
        and "created 1 library cells" in combined
    )
    if require_clean_layers and "[WARNING ODB-0176]" in combined:
        ok = False
    return ok, proc.returncode


def run_tile_pnr(
    design: str,
    pdk: str,
    num_macros: int,
    macro_depth: int,
    macro_width: int,
    compute_area_um2: float,
    clock_period_ns: float,
    out_dir: str | Path,
    dry_run: bool = False,
    ports: int = 1,
    target_util: float = 0.60,
    halo_um: float | None = None,
    margin_um: float | None = None,
    netlist_path: str | Path | None = None,
    sta_report_path: str | Path | None = None,
    pnr_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate SRAM views, floorplan, OpenROAD Tcl/SDC, PnR report, and manifest."""
    validate_tile_inputs(
        design=design,
        pdk=pdk,
        num_macros=num_macros,
        macro_depth=macro_depth,
        macro_width=macro_width,
        compute_area_um2=compute_area_um2,
        clock_period_ns=clock_period_ns,
        ports=ports,
    )

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    # 1. Generate SRAM macro (.lef, .lib, .sv + sram_macro.json)
    macro_name = f"{design}_sram_{macro_depth}x{macro_width}"
    macro_summary = neon_sram_macro.generate_macro(
        name=macro_name,
        depth=macro_depth,
        width=macro_width,
        pdk=pdk,
        ports=ports,
        out_dir=root,
    )
    macro_json_path = root / "sram_macro.json"
    _write_json(macro_json_path, macro_summary)
    macro_lef = Path(macro_summary["files"]["lef"])
    macro_lib = Path(macro_summary["files"]["lib"])
    macro_sv = Path(macro_summary["files"]["sv"])

    # 2. Generate overlap-free floorplan (place_macros.tcl + floorplan.json)
    place_macros_tcl = root / "place_macros.tcl"
    floorplan_json = root / "floorplan.json"
    floorplan_report = neon_floorplan.plan_floorplan(
        design_name=design,
        pdk=pdk,
        macro_name=macro_name,
        num_macros=num_macros,
        macro_width_um=float(macro_summary["width_um"]),
        macro_height_um=float(macro_summary["height_um"]),
        compute_area_um2=compute_area_um2,
        target_util=target_util,
        halo_um=halo_um,
        margin_um=margin_um,
        tcl_path=place_macros_tcl,
        json_path=floorplan_json,
    )

    # 3. Emit stub Verilog netlist (unless external netlist provided), tile.sdc, run_tile_pnr.tcl, check_views.tcl
    if netlist_path is not None:
        resolved_netlist = Path(netlist_path)
        stub_verilog_path: Path | None = None
    else:
        stub_verilog_path = root / f"{design}_stub.v"
        stub_verilog_path.write_text(
            generate_stub_netlist(
                design=design,
                macro_name=macro_name,
                num_macros=num_macros,
                addr_bits=int(macro_summary["addr_bits"]),
                width=macro_width,
                ports=ports,
            ),
            encoding="utf-8",
        )
        resolved_netlist = stub_verilog_path

    pdk_views = resolve_pdk_views(pdk)

    sdc_path = root / "tile.sdc"
    sdc_path.write_text(
        generate_sdc(design=design, pdk=pdk, clock_period_ns=clock_period_ns, ports=ports),
        encoding="utf-8",
    )

    run_tcl_path = root / "run_tile_pnr.tcl"
    run_tcl_path.write_text(
        generate_run_tile_pnr_tcl(
            design=design,
            pdk=pdk,
            macro_lef=macro_lef,
            macro_lib=macro_lib,
            netlist_path=resolved_netlist,
            place_macros_tcl=place_macros_tcl,
            sdc_path=sdc_path,
            clock_period_ns=clock_period_ns,
            pdk_views=pdk_views,
        ),
        encoding="utf-8",
    )

    check_views_tcl = root / "check_views.tcl"
    check_views_tcl.write_text(
        generate_check_views_tcl(
            macro_lef=macro_lef,
            macro_lib=macro_lib,
            pdk_views=pdk_views,
        ),
        encoding="utf-8",
    )

    # 4. Validate LEF+Lib loading in OpenROAD when not --dry-run and OpenROAD exists
    openroad_bin = None if dry_run else find_openroad()
    openroad_views_ok: bool | None = None
    openroad_returncode: int | None = None
    check_views_log: Path | None = None

    if dry_run:
        openroad_status = "dry_run"
    elif openroad_bin is None:
        openroad_status = "not_found"
    else:
        check_views_log = root / "check_views.log"
        openroad_views_ok, openroad_returncode = verify_openroad_views(
            openroad_bin=openroad_bin,
            check_views_tcl=check_views_tcl,
            log_path=check_views_log,
            require_clean_layers=bool(pdk_views["tech_lef_exists"]),
        )
        openroad_status = "passed" if openroad_views_ok else "failed"

    # 5. Build PnR report bundle + offline HTML dashboard via neon_pnr_report
    sta_parsed = (
        neon_pnr_report.parse_sta_report(Path(sta_report_path).read_text(encoding="utf-8"))
        if sta_report_path is not None
        else None
    )
    pnr_summary: dict[str, Any] = {
        "die_area_um2": floorplan_report["die_area_um2"],
        "stdcell_area_um2": floorplan_report["compute_area_um2"],
        "utilization_pct": round(float(floorplan_report["target_util"]) * 100.0, 2),
        "clock_period_ns": clock_period_ns,
    }
    if pnr_log_path is not None:
        parsed_log = neon_pnr_report.parse_pnr_summary(
            Path(pnr_log_path).read_text(encoding="utf-8")
        )
        for key, val in parsed_log.items():
            if val is not None:
                pnr_summary[key] = val

    bundle = neon_pnr_report.build_report_bundle(sta=sta_parsed, pnr_summary=pnr_summary)
    bundle_json_path = root / "pnr_report_bundle.json"
    dashboard_html_path = root / "pnr_dashboard.html"
    _write_json(bundle_json_path, bundle)
    dashboard_html_path.write_text(
        neon_pnr_report.render_dashboard_html(bundle),
        encoding="utf-8",
    )

    manifest_path = root / "tile_pnr_manifest.json"
    manifest: dict[str, Any] = {
        "model_kind": "openroad_tile_pnr",
        "design": design,
        "pdk": pdk,
        "macro_name": macro_name,
        "num_macros": num_macros,
        "macro_depth": macro_depth,
        "macro_width": macro_width,
        "ports": ports,
        "compute_area_um2": compute_area_um2,
        "clock_period_ns": clock_period_ns,
        "target_freq_mhz": round(1000.0 / clock_period_ns, 3),
        "dry_run": dry_run,
        "openroad_available": openroad_bin is not None,
        "openroad_binary": openroad_bin,
        "openroad_views_ok": openroad_views_ok,
        "openroad_status": openroad_status,
        "openroad_returncode": openroad_returncode,
        "pdk_views_found": bool(pdk_views["found"]),
        "pdk_files": {
            "tech_lef": pdk_views["tech_lef"],
            "std_lef": pdk_views["std_lef"],
            "std_libs": pdk_views["std_libs"],
        },
        "sram_macro": {
            "macro_name": macro_summary["macro_name"],
            "width_um": macro_summary["width_um"],
            "height_um": macro_summary["height_um"],
            "area_um2": macro_summary["area_um2"],
            "access_time_ps": macro_summary["access_time_ps"],
            "max_freq_ghz": macro_summary["max_freq_ghz"],
        },
        "floorplan": {
            "die_bbox_um": floorplan_report["die_bbox_um"],
            "core_bbox_um": floorplan_report["core_bbox_um"],
            "die_area_um2": floorplan_report["die_area_um2"],
            "core_area_um2": floorplan_report["core_area_um2"],
            "macro_area_pct": floorplan_report["macro_area_pct"],
            "multicast_hpwl_um": floorplan_report["multicast_hpwl_um"],
            "overlap_count": floorplan_report["overlap_count"],
            "ring_counts": floorplan_report["ring_counts"],
        },
        "pnr_report": bundle,
        "artifacts": {
            "lef": str(macro_lef),
            "lib": str(macro_lib),
            "sv": str(macro_sv),
            "sram_macro_json": str(macro_json_path),
            "place_macros_tcl": str(place_macros_tcl),
            "floorplan_json": str(floorplan_json),
            "netlist": str(resolved_netlist),
            "stub_verilog": str(stub_verilog_path) if stub_verilog_path else None,
            "tile_sdc": str(sdc_path),
            "run_tile_pnr_tcl": str(run_tcl_path),
            "check_views_tcl": str(check_views_tcl),
            "check_views_log": str(check_views_log) if check_views_log else None,
            "pnr_report_bundle_json": str(bundle_json_path),
            "pnr_dashboard_html": str(dashboard_html_path),
            "manifest_json": str(manifest_path),
        },
    }
    _write_json(manifest_path, manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for neon_openroad_tile."""
    parser = argparse.ArgumentParser(
        description="Automated OpenROAD tile physical-design script & report runner."
    )
    parser.add_argument("--design", required=True, help="Top-level tile module name.")
    parser.add_argument(
        "--pdk",
        required=True,
        choices=sorted(TILE_PDKS),
        help="Target PDK (asap7 or sky130).",
    )
    parser.add_argument("--num-macros", required=True, type=int, help="Number of SRAM macros.")
    parser.add_argument("--macro-depth", required=True, type=int, help="SRAM macro word depth.")
    parser.add_argument("--macro-width", required=True, type=int, help="SRAM macro word width in bits.")
    parser.add_argument(
        "--compute-area-um2",
        required=True,
        type=float,
        help="Compute standard-cell area in um^2.",
    )
    parser.add_argument(
        "--clock-period-ns",
        required=True,
        type=float,
        help="Target clock period in nanoseconds.",
    )
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate all scripts and manifests without invoking OpenROAD.",
    )
    parser.add_argument(
        "--ports",
        type=int,
        choices=(1, 2),
        default=1,
        help="SRAM macro RW port count (1 or 2; default: 1).",
    )
    parser.add_argument(
        "--target-util",
        type=float,
        default=0.60,
        help="Target compute standard-cell utilization in (0, 1] (default: 0.60).",
    )
    parser.add_argument("--halo-um", type=float, default=None, help="Optional macro halo in um.")
    parser.add_argument("--margin-um", type=float, default=None, help="Optional die-to-core margin in um.")
    parser.add_argument("--netlist", type=Path, default=None, help="Optional synthesized Verilog netlist.")
    parser.add_argument("--sta-report", type=Path, default=None, help="Optional OpenSTA report to bundle.")
    parser.add_argument("--pnr-log", type=Path, default=None, help="Optional PnR summary/metrics file to bundle.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = run_tile_pnr(
            design=args.design,
            pdk=args.pdk,
            num_macros=args.num_macros,
            macro_depth=args.macro_depth,
            macro_width=args.macro_width,
            compute_area_um2=args.compute_area_um2,
            clock_period_ns=args.clock_period_ns,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
            ports=args.ports,
            target_util=args.target_util,
            halo_um=args.halo_um,
            margin_um=args.margin_um,
            netlist_path=args.netlist,
            sta_report_path=args.sta_report,
            pnr_log_path=args.pnr_log,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
