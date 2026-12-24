#!/usr/bin/env python3
"""Incremental OpenROAD/OpenDB post-route `.odb` ECO & local physical remapping engine.

Wraps real OpenROAD (``asic/librelane.sh openroad``) to perform non-destructive
incremental Engineering Change Orders (ECOs) on existing post-route ``.odb``
databases without mutating the source run directory.

Supported ECO modes:
- ``drv``: Max-slew / max-cap / max-fanout repair via ``repair_design``.
- ``timing``: Setup and hold closure via ``repair_timing -setup`` and ``-hold``.
- ``leakage``: Power/leakage recovery on positive-slack paths via
  ``repair_timing -recover_power`` plus OpenDB multi-Vt / drive-downsize
  ``swap_master`` pass.
- ``local_remap``: Timing-driven local physical-context logic restructuring
  (modeled on arXiv:2610.01918): analyzes critical-path combinational cones
  with OpenDB physical bounding-box wire spans, ranks pin-swap / cell-swap
  candidates, and executes targeted
  ``swap_master``.
- ``all``: Combined ``drv`` -> ``timing`` -> ``local_remap`` -> ``leakage`` ->
  final ``drv`` cleanup pass.

After ECO edits, runs incremental legalization (``detailed_placement``),
selects endpoint-changed nets for global routing, and runs detailed routing to
route the resulting unrouted wires. Detailed routing may also adjust nearby
routes. OpenRCX parasitic extraction and before-vs-after OpenSTA reports follow.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_MODES = ("drv", "timing", "leakage", "local_remap", "all")


@dataclass
class RunAssets:
    design_name: str
    pdk: str
    std_cell_library: str
    odb_path: str
    sdc_path: str
    liberty_paths: list[str]
    spef_path: str | None = None
    rcx_rules_path: str | None = None
    corner: str = "ss"
    rt_min_layer: str | None = None
    rt_max_layer: str | None = None
    grt_layer_adjustments: list[float] = field(default_factory=list)
    run_dir: str | None = None
    full_pnr_wall_s: float | None = None


@dataclass
class EcoMetrics:
    setup_wns_ns: float | None = None
    setup_tns_ns: float | None = None
    hold_wns_ns: float | None = None
    hold_tns_ns: float | None = None
    max_slew_violations: int = 0
    max_cap_violations: int = 0
    max_fanout_violations: int = 0
    internal_power_w: float | None = None
    switching_power_w: float | None = None
    leakage_power_w: float | None = None
    total_power_w: float | None = None
    instance_count: int | None = None
    stdcell_count: int | None = None
    cell_area_um2: float | None = None
    utilization_pct: float | None = None


@dataclass
class EcoDelta:
    setup_wns_ns: float | None = None
    setup_tns_ns: float | None = None
    hold_wns_ns: float | None = None
    hold_tns_ns: float | None = None
    max_slew_violations: int = 0
    max_cap_violations: int = 0
    max_fanout_violations: int = 0
    leakage_power_w: float | None = None
    leakage_power_pct: float | None = None
    total_power_w: float | None = None
    instance_count: int | None = None
    cell_area_um2: float | None = None


@dataclass
class LocalRemapCandidate:
    instance: str
    master: str
    slack_ns: float
    wire_span_um: float
    fanout: int
    priority_score: float
    suggested_action: str
    target_master: str | None = None
    applied: bool = False


@dataclass
class EcoConfig:
    mode: str = "all"
    slew_margin_pct: float = 15.0
    cap_margin_pct: float = 10.0
    setup_margin_ns: float = 0.0
    hold_margin_ns: float = 0.0
    recover_power_pct: int = 20
    leakage_slack_threshold_ns: float = 1.0
    remap_max_candidates: int = 25
    congestion_iterations: int = 30
    skip_detailed_route: bool = False
    timeout_s: int = 600


@dataclass
class EcoReport:
    design: str
    pdk: str
    corner: str
    mode: str
    status: str
    measurement_kind: str
    model_kind: str
    input_odb: str
    output_odb: str | None
    output_spef: str | None
    output_drc: str | None
    tcl_script_path: str
    before: EcoMetrics
    after: EcoMetrics
    delta: EcoDelta
    eco_wall_s: float
    full_pnr_wall_s: float | None = None
    speedup_vs_full_pnr: float | None = None
    drc_violations: int | None = None
    leakage_swaps_applied: int = 0
    local_remap_candidates: list[LocalRemapCandidate] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    selected_nets: int | None = None
    retained_nets: int | None = None
    turnaround_fraction: float | None = None
    turnaround_under_10pct: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_openroad_cmd(override: Sequence[str] | None = None) -> list[str]:
    if override:
        return list(override)
    if os.environ.get("NEON_ECO_OPENROAD"):
        return [os.environ["NEON_ECO_OPENROAD"]]
    librelane_sh = REPO_ROOT / "asic" / "librelane.sh"
    if librelane_sh.exists():
        return [str(librelane_sh), "openroad"]
    return ["openroad"]


def _tcl_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")
    return f'"{escaped}"'


def _pick_liberty_for_corner(lib_map: dict[str, list[str]], corner: str) -> tuple[str, list[str]]:
    """Select liberty paths matching corner ('ss', 'tt', 'ff', or 'auto' -> 'ss')."""
    wanted = "ss" if corner == "auto" else corner.lower()
    # Exact key match first
    for key, paths in lib_map.items():
        if key.lower() == wanted and paths:
            return key, list(paths)
    # Substring match (e.g. '*_ss_100C_1v60' matches 'ss')
    for key, paths in lib_map.items():
        if f"_{wanted}_" in key.lower() or key.lower().endswith(f"_{wanted}"):
            if paths:
                return key, list(paths)
    # Fallback to first available
    for key, paths in lib_map.items():
        if paths:
            return key, list(paths)
    return wanted, []


def _extract_full_pnr_wall_s(run_dir: Path) -> float | None:
    """Attempt to extract total PnR wall-clock time from LibreLane run artifacts."""
    metrics_path = run_dir / "final" / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            for key in ("flow__runtime__total", "runtime__total"):
                val = metrics.get(key)
                if type(val) in (int, float) and 0 < val < float("inf"):
                    return float(val)
        except (OSError, json.JSONDecodeError):
            pass
    # Fallback: sum step timestamps if flow.log exists (not required)
    runtime_json = run_dir / "runtime.json"
    if runtime_json.exists():
        try:
            rt = json.loads(runtime_json.read_text(encoding="utf-8"))
            if isinstance(rt, dict) and type(rt.get("total_s")) in (int, float) and 0 < rt["total_s"] < float("inf"):
                return float(rt["total_s"])
        except (OSError, json.JSONDecodeError):
            pass
    return None


def discover_run_assets(run_dir: str | Path, corner: str = "ss") -> RunAssets:
    """Discover `.odb`, `.sdc`, `.lib`, `.spef`, and RCX rules from a LibreLane run dir.

    Read-only: never writes to ``run_dir``.
    """
    rdir = Path(run_dir).resolve()
    resolved_path = rdir / "resolved.json"
    if not resolved_path.exists():
        raise FileNotFoundError(f"resolved.json not found in run dir: {rdir}")
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))

    design = str(resolved.get("DESIGN_NAME") or rdir.parent.parent.name)
    pdk = str(resolved.get("PDK") or "unknown")
    scl = str(resolved.get("STD_CELL_LIBRARY") or "unknown")

    odb_candidates = list((rdir / "final" / "odb").glob("*.odb"))
    if not odb_candidates:
        raise FileNotFoundError(f"No final .odb found under {rdir / 'final' / 'odb'}")
    odb_path = next((p for p in odb_candidates if p.stem == design), odb_candidates[0])

    sdc_candidates = list((rdir / "final" / "sdc").glob("*.sdc"))
    if not sdc_candidates:
        raise FileNotFoundError(f"No final .sdc found under {rdir / 'final' / 'sdc'}")
    sdc_path = next((p for p in sdc_candidates if p.stem == design), sdc_candidates[0])

    spef_path: Path | None = None
    for sub in ("nom", "max", "min", ""):
        spef_dir = (rdir / "final" / "spef" / sub) if sub else (rdir / "final" / "spef")
        if spef_dir.exists():
            spefs = list(spef_dir.glob("*.spef"))
            if spefs:
                spef_path = spefs[0]
                break

    lib_map = resolved.get("LIB") or {}
    if not isinstance(lib_map, dict) or not lib_map:
        raise ValueError(f"No LIB entries found in {resolved_path}")
    matched_corner, liberty_paths = _pick_liberty_for_corner(lib_map, corner)
    if not liberty_paths:
        raise ValueError(f"Could not resolve Liberty files for corner '{corner}' in {resolved_path}")

    rcx_map = resolved.get("RCX_RULESETS") or {}
    rcx_rules: str | None = None
    if isinstance(rcx_map, dict):
        for key in ("nom_*", "nom", "max_*", "min_*"):
            if key in rcx_map and rcx_map[key]:
                rcx_rules = str(rcx_map[key])
                break
        if rcx_rules is None and rcx_map:
            rcx_rules = str(next(iter(rcx_map.values())))

    grt_adj_raw = resolved.get("GRT_LAYER_ADJUSTMENTS") or []
    grt_adj = [float(x) for x in grt_adj_raw] if isinstance(grt_adj_raw, list) else []

    return RunAssets(
        design_name=design,
        pdk=pdk,
        std_cell_library=scl,
        odb_path=str(odb_path),
        sdc_path=str(sdc_path),
        liberty_paths=[str(p) for p in liberty_paths],
        spef_path=str(spef_path) if spef_path else None,
        rcx_rules_path=rcx_rules,
        corner=matched_corner,
        rt_min_layer=resolved.get("RT_MIN_LAYER"),
        rt_max_layer=resolved.get("RT_MAX_LAYER"),
        grt_layer_adjustments=grt_adj,
        run_dir=str(rdir),
        full_pnr_wall_s=_extract_full_pnr_wall_s(rdir),
    )


def _tcl_metrics_block(phase: str) -> str:
    """Emit Tcl commands that print structured metrics for BEFORE or AFTER."""
    return f"""
puts "NEON_ECO_PHASE_START {phase}"
puts "NEON_WNS_MAX"
catch {{ report_worst_slack -max -digits 4 }}
puts "NEON_WNS_MIN"
catch {{ report_worst_slack -min -digits 4 }}
puts "NEON_TNS_MAX"
catch {{ report_tns -max -digits 4 }}
puts "NEON_TNS_MIN"
catch {{ report_tns -min -digits 4 }}
puts "NEON_CHECK_TYPES"
catch {{ report_check_types -max_slew -max_cap -max_fanout -violators }}
puts "NEON_POWER"
catch {{ report_power -digits 6 }}
puts "NEON_DESIGN_AREA"
catch {{ report_design_area }}
set _blk [ord::get_db_block]
set _insts [$_blk getInsts]
set _total_insts [llength $_insts]
set _std_insts 0
foreach _i $_insts {{
    set _m [$_i getMaster]
    if {{[$_m getType] ne "CORE_SPACER" && [$_m getType] ne "CORE_WELLTAP" && [$_m getType] ne "ENDCAP"}} {{
        incr _std_insts
    }}
}}
puts "NEON_INSTANCE_COUNTS $_total_insts $_std_insts"
puts "NEON_ECO_PHASE_END {phase}"
"""


def _tcl_clear_signal_routes() -> str:
    """Clear non-special (signal) wires & guides so incremental/fresh routing runs cleanly."""
    return """
set _blk [ord::get_db_block]
foreach _net [$_blk getNets] {
    if {![$_net isSpecial]} {
        set _w [$_net getWire]
        if {$_w ne "NULL"} {
            odb::dbWire_destroy $_w
        }
        $_net clearGuides
    }
}
"""


def _tcl_route_snapshot() -> str:
    """Capture signal endpoints before resizer and placement edits."""
    return """
proc eco_signature {net} {
    set pins {}
    foreach pin [$net getITerms] {
        set inst [$pin getInst]
        lappend pins [list [$inst getName] [[$pin getMTerm] getName] \
            [[$inst getMaster] getName] [$inst getLocation] [$inst getOrient]]
    }
    return [lsort $pins]
}
set _blk [ord::get_db_block]
foreach net [$_blk getNets] {
    if {![$net isSpecial]} {
        set eco_before([$net getName]) [eco_signature $net]
    }
}
"""


def _tcl_legalize_local() -> str:
    """Keep DPL from changing pin positions on stationary mirrored cells."""
    return """
foreach cell [$_blk getInsts] {
    if {[$cell getPlacementStatus] ne "PLACED"} { continue }
    set eco_location([$cell getName]) [$cell getLocation]
    set eco_orientation([$cell getName]) [$cell getOrient]
}
detailed_placement
set eco_restored 0
foreach cell [$_blk getInsts] {
    set name [$cell getName]
    if {![info exists eco_location($name)] || [$cell getLocation] ne $eco_location($name)} { continue }
    # Restore only horizontal mirrors, never a change in row orientation.
    set pair [list $eco_orientation($name) [$cell getOrient]]
    if {$pair ni {{MY R0} {R0 MY} {R180 MX} {MX R180}}} { continue }
    $cell setOrient $eco_orientation($name)
    $cell setLocation {*}$eco_location($name)
    incr eco_restored
}
puts "NEON_RESTORED_ORIENTATIONS $eco_restored"
unset -nocomplain eco_location eco_orientation
check_placement -verbose
"""


def _tcl_ripup_changed() -> str:
    """Invalidate wires only on edited nets before GRT rebuilds their routes."""
    return """
set eco_changed 0
set eco_kept 0
set eco_changed_nets {}
foreach net [$_blk getNets] {
    if {[$net isSpecial]} { continue }
    set name [$net getName]
    if {[info exists eco_before($name)] && $eco_before($name) eq [eco_signature $net]} {
        incr eco_kept
        continue
    }
    incr eco_changed
    lappend eco_changed_nets $net
    set wire [$net getWire]
    if {$wire ne "NULL"} { odb::dbWire_destroy $wire }
}
# Use the same native entry point as set_nets_to_route without passing
# escaped DEF bus names through get_nets pattern matching a second time.
foreach net $eco_changed_nets {
    grt::add_net_to_route $net
    puts "NEON_SELECTED_NET [$net getName]"
}
puts "NEON_ECO_NETS changed=$eco_changed retained=$eco_kept"
unset -nocomplain eco_before
"""


def _tcl_local_remap_pass(max_candidates: int) -> str:
    """Emit Tcl for timing-driven local physical-context candidate analysis & remapping.

    Modeled on arXiv:2610.01918: inspects combinational cells on worst-slack paths,
    computes physical bounding-box wire span of their connected nets from OpenDB,
    ranks candidates by slack deficit * wire span, and applies targeted drive swaps.
    """
    return f"""
puts "NEON_LOCAL_REMAP_START"
proc _neon_find_stronger_master {{master_name}} {{
    set db [ord::get_db]
    # Try drive-strength upsize (e.g. *_1 -> *_2 -> *_4 or *x1 -> *x2 -> *x4)
    if {{[regexp {{^(.*_)([0-9]+)$}} $master_name -> prefix drv]}} {{
        foreach next_drv [list [expr {{$drv * 2}}] [expr {{$drv + 1}}] [expr {{$drv + 2}}]] {{
            set cand "${{prefix}}${{next_drv}}"
            if {{[$db findMaster $cand] ne "NULL"}} {{
                return $cand
            }}
        }}
    }}
    return ""
}}

set _blk [ord::get_db_block]
set _dbu [expr {{double([$_blk getDbUnitsPerMicron])}}]
set _cands [list]
foreach _inst [$_blk getInsts] {{
    set _master [$_inst getMaster]
    if {{[$_master getType] ne "CORE"}} {{ continue }}
    set _mname [$_master getName]
    if {{[string match "*fill*" $_mname] || [string match "*tap*" $_mname] || [string match "*decap*" $_mname] || [string match "*clk*" $_mname] || [string match "*df*" $_mname] || [string match "*dff*" $_mname]}} {{
        continue
    }}
    set _worst_slack 1e9
    set _fanout 0
    set _min_x 1e18
    set _min_y 1e18
    set _max_x -1e18
    set _max_y -1e18
    foreach _iterm [$_inst getITerms] {{
        set _net [$_iterm getNet]
        if {{$_net eq "NULL" || [$_net isSpecial]}} {{ continue }}
        set _pin_name "[ $_inst getName ]/[ [$_iterm getMTerm] getName ]"
        set _pin [get_pins -quiet $_pin_name]
        if {{[llength $_pin] > 0}} {{
            if {{![catch {{set _sl [get_property [lindex $_pin 0] slack_max]}}]}} {{
                if {{[string is double -strict $_sl] && $_sl < $_worst_slack}} {{
                    set _worst_slack $_sl
                }}
            }}
        }}
        if {{[$_iterm getIoType] eq "OUTPUT"}} {{
            set _fanout [expr {{[llength [$_net getITerms]] - 1}}]
        }}
        foreach _nt [$_net getITerms] {{
            set _nb [ [$_nt getInst] getBBox ]
            set _cx [expr {{([$_nb xMin] + [$_nb xMax]) / 2.0}}]
            set _cy [expr {{([$_nb yMin] + [$_nb yMax]) / 2.0}}]
            if {{$_cx < $_min_x}} {{ set _min_x $_cx }}
            if {{$_cx > $_max_x}} {{ set _max_x $_cx }}
            if {{$_cy < $_min_y}} {{ set _min_y $_cy }}
            if {{$_cy > $_max_y}} {{ set _max_y $_cy }}
        }}
    }}
    if {{$_worst_slack < 1e8 && $_max_x > $_min_x}} {{
        set _span_um [expr {{(($_max_x - $_min_x) + ($_max_y - $_min_y)) / $_dbu}}]
        set _deficit [expr {{$_worst_slack < 0.0 ? (-$_worst_slack + 0.5) : (0.5 / (1.0 + $_worst_slack))}}]
        set _score [expr {{$_deficit * (1.0 + $_span_um / 50.0)}}]
        lappend _cands [list $_score [$_inst getName] $_mname $_worst_slack $_span_um $_fanout]
    }}
}}
set _sorted [lsort -real -decreasing -index 0 $_cands]
set _top_n [lrange $_sorted 0 [expr {{{max_candidates} - 1}}]]
foreach _c $_top_n {{
    lassign $_c _sc _iname _mname _sl _span _fo
    set _target [_neon_find_stronger_master $_mname]
    set _applied 0
    set _action "skip"
    if {{$_sl < 0.0 && $_target ne ""}} {{
        set _action "replace_cell"
        if {{![catch {{replace_cell $_iname $_target}}]}} {{
            set _applied 1
        }}
    }}
    puts [format "NEON_REMAP_CANDIDATE %s|%s|%.4f|%.2f|%d|%.4f|%s|%s|%d" $_iname $_mname $_sl $_span $_fo $_sc $_action $_target $_applied]
}}
puts "NEON_LOCAL_REMAP_END"
"""


def _tcl_leakage_pass(recover_power_pct: int, setup_margin_ns: float, slack_thresh_ns: float) -> str:
    """Emit Tcl for power/leakage recovery on positive-slack paths."""
    return f"""
puts "NEON_LEAKAGE_PASS_START"
catch {{ repair_timing -recover_power {recover_power_pct} -setup_margin {setup_margin_ns} }}
proc _neon_find_smaller_master {{master_name}} {{
    set db [ord::get_db]
    # Prefer higher-Vt equivalent if present (e.g. *_lvt -> *_rvt -> *_hvt)
    if {{[string match "*_lvt*" $master_name]}} {{
        set rvt [string map {{"_lvt" "_rvt"}} $master_name]
        if {{[$db findMaster $rvt] ne "NULL"}} {{ return $rvt }}
    }}
    if {{[string match "*_rvt*" $master_name]}} {{
        set hvt [string map {{"_rvt" "_hvt"}} $master_name]
        if {{[$db findMaster $hvt] ne "NULL"}} {{ return $hvt }}
    }}
    # Otherwise downsize drive strength (e.g. *_4 -> *_2 -> *_1)
    if {{[regexp {{^(.*_)([0-9]+)$}} $master_name -> prefix drv]}} {{
        if {{$drv > 1}} {{
            foreach next_drv [list [expr {{$drv / 2}}] [expr {{$drv - 1}}]] {{
                if {{$next_drv >= 1}} {{
                    set cand "${{prefix}}${{next_drv}}"
                    if {{[$db findMaster $cand] ne "NULL"}} {{
                        return $cand
                    }}
                }}
            }}
        }}
    }}
    return ""
}}
set _blk [ord::get_db_block]
set _swaps 0
foreach _inst [$_blk getInsts] {{
    if {{$_swaps >= 40}} {{ break }}
    set _master [$_inst getMaster]
    if {{[$_master getType] ne "CORE"}} {{ continue }}
    set _mname [$_master getName]
    if {{[string match "*fill*" $_mname] || [string match "*tap*" $_mname] || [string match "*decap*" $_mname] || [string match "*clk*" $_mname] || [string match "*df*" $_mname] || [string match "*dff*" $_mname]}} {{
        continue
    }}
    set _target [_neon_find_smaller_master $_mname]
    if {{$_target eq ""}} {{ continue }}
    set _min_sl 1e9
    foreach _iterm [$_inst getITerms] {{
        if {{[$_iterm getIoType] ne "OUTPUT"}} {{ continue }}
        set _pin_name "[ $_inst getName ]/[ [$_iterm getMTerm] getName ]"
        set _pin [get_pins -quiet $_pin_name]
        if {{[llength $_pin] > 0}} {{
            if {{![catch {{set _sl [get_property [lindex $_pin 0] slack_max]}}]}} {{
                if {{[string is double -strict $_sl] && $_sl < $_min_sl}} {{
                    set _min_sl $_sl
                }}
            }}
        }}
    }}
    if {{$_min_sl < 1e8 && $_min_sl > {slack_thresh_ns}}} {{
        if {{![catch {{replace_cell [$_inst getName] $_target}}]}} {{
            incr _swaps
        }}
    }}
}}
puts "NEON_LEAKAGE_SWAPS $_swaps"
puts "NEON_LEAKAGE_PASS_END"
"""


def generate_eco_tcl(
    assets: RunAssets,
    out_dir: str | Path,
    config: EcoConfig,
) -> tuple[str, dict[str, str]]:
    """Build the OpenROAD Tcl script for incremental `.odb` ECO.

    Returns ``(tcl_text, artifact_paths)``.
    """
    if config.mode not in VALID_MODES:
        raise ValueError(f"Unsupported ECO mode '{config.mode}'; expected one of {VALID_MODES}")

    odir = Path(out_dir).resolve()
    artifacts = {
        "odb": str(odir / f"{assets.design_name}.eco.odb"),
        "spef": str(odir / f"{assets.design_name}.eco.spef"),
        "verilog": str(odir / f"{assets.design_name}.eco.nl.v"),
        "guide": str(odir / f"{assets.design_name}.eco.guide"),
        "drc": str(odir / f"{assets.design_name}.eco.drc.rpt"),
        "tcl": str(odir / f"{assets.design_name}.eco.tcl"),
    }

    lines: list[str] = [
        f"# Auto-generated by tools/neon_eco.py (mode={config.mode}, design={assets.design_name})",
        f"read_db {_tcl_quote(assets.odb_path)}",
    ]
    for lib in assets.liberty_paths:
        lines.append(f"read_liberty {_tcl_quote(lib)}")
    lines.append(f"read_sdc {_tcl_quote(assets.sdc_path)}")
    lines.append("catch { set_propagated_clock [all_clocks] }")
    if assets.rt_min_layer:
        # Read_db restores layer RCs, but not resizer wire RC selection.
        lines.append(f"set_wire_rc -layer {_tcl_quote(assets.rt_min_layer)}")

    # Baseline parasitics for exact BEFORE measurement
    if assets.spef_path and Path(assets.spef_path).exists():
        lines.append(f"read_spef {_tcl_quote(assets.spef_path)}")
    elif assets.rcx_rules_path and Path(assets.rcx_rules_path).exists():
        lines.append("define_process_corner -ext_model_index 0 X")
        lines.append(f"extract_parasitics -ext_model_file {_tcl_quote(assets.rcx_rules_path)}")
    else:
        lines.append("estimate_parasitics -placement")

    lines.append(_tcl_metrics_block("BEFORE"))

    # Prepare for incremental physical edits
    lines.append("catch { remove_fillers }")
    lines.append(_tcl_route_snapshot())

    if assets.rt_min_layer and assets.rt_max_layer:
        lines.append(
            f"set_routing_layers -signal {assets.rt_min_layer}-{assets.rt_max_layer} "
            f"-clock {assets.rt_min_layer}-{assets.rt_max_layer}"
        )

    # Keep extracted RC during resizing. A preliminary GRT skips already
    # wired nets and leaves the resizer with incomplete routing trees.

    # Execute requested ECO passes
    if config.mode in ("drv", "all"):
        lines.append(
            f"repair_design -slew_margin {config.slew_margin_pct} -cap_margin {config.cap_margin_pct}"
        )
    if config.mode in ("timing", "all"):
        lines.append(
            f"catch {{ repair_timing -setup -setup_margin {config.setup_margin_ns} -repair_tns 100 }}"
        )
        lines.append(
            f"catch {{ repair_timing -hold -hold_margin {config.hold_margin_ns} "
            f"-setup_margin {config.setup_margin_ns} }}"
        )
    if config.mode in ("local_remap", "all"):
        lines.append(_tcl_local_remap_pass(config.remap_max_candidates))
        # A full setup pass can resize outside the selected neighborhood and
        # hit an uninitialized GRT dirty-net callback in standalone local mode.
        if config.mode == "all":
            lines.append(f"catch {{ repair_timing -setup -setup_margin {config.setup_margin_ns} -repair_tns 100 }}")
    if config.mode in ("leakage", "all"):
        lines.append(
            _tcl_leakage_pass(
                config.recover_power_pct,
                config.setup_margin_ns,
                config.leakage_slack_threshold_ns,
            )
        )
    if config.mode == "all":
        lines.append(
            f"repair_design -slew_margin {config.slew_margin_pct} -cap_margin {config.cap_margin_pct}"
        )

    # Incremental legalization & global route closure
    lines.append(_tcl_legalize_local())
    lines.append(_tcl_ripup_changed())
    lines.append("if {$eco_changed > 0} {")
    lines.append(
        f"global_route -congestion_iterations {config.congestion_iterations} -allow_congestion"
    )
    lines.append(f"write_guides {_tcl_quote(artifacts['guide'])}")

    if not config.skip_detailed_route:
        threads = max(1, min(os.cpu_count() or 2, 4))
        lines.append(f"set_thread_count {threads}")
        lines.append(
            f"detailed_route -output_drc {_tcl_quote(artifacts['drc'])} -droute_end_iter 20 -verbose 0"
        )
    lines.append("}")

    if not config.skip_detailed_route:
        if assets.rcx_rules_path and Path(assets.rcx_rules_path).exists():
            lines.append("define_process_corner -ext_model_index 0 X")
            lines.append(
                f"extract_parasitics -ext_model_file {_tcl_quote(assets.rcx_rules_path)}"
            )
            lines.append(f"write_spef {_tcl_quote(artifacts['spef'])}")
        else:
            lines.append("estimate_parasitics -global_routing")
    else:
        lines.append("estimate_parasitics -global_routing")

    lines.append(f"write_db {_tcl_quote(artifacts['odb'])}")
    lines.append(f"write_verilog {_tcl_quote(artifacts['verilog'])}")
    lines.append(_tcl_metrics_block("AFTER"))
    lines.append('puts "NEON_ECO_DONE"')
    lines.append("exit")

    return "\n".join(lines) + "\n", artifacts


def _parse_float_after(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def parse_eco_phase_metrics(log_text: str, phase: str) -> EcoMetrics:
    """Parse structured BEFORE or AFTER metrics from OpenROAD stdout."""
    start_marker = f"NEON_ECO_PHASE_START {phase}"
    end_marker = f"NEON_ECO_PHASE_END {phase}"
    start_idx = log_text.find(start_marker)
    end_idx = log_text.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return EcoMetrics()
    block = log_text[start_idx:end_idx]

    wns_max = _parse_float_after(block, r"worst slack max\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
    wns_min = _parse_float_after(block, r"worst slack min\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
    tns_max = _parse_float_after(block, r"tns max\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
    tns_min = _parse_float_after(block, r"tns min\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")

    # Parse report_check_types -max_slew -max_cap -max_fanout -violators
    slew_vio = 0
    cap_vio = 0
    fanout_vio = 0
    check_start = block.find("NEON_CHECK_TYPES")
    power_start = block.find("NEON_POWER")
    if check_start != -1 and power_start != -1 and power_start > check_start:
        check_sec = block[check_start:power_start]
        current_kind: str | None = None
        for raw_line in check_sec.splitlines():
            line = raw_line.strip()
            low = line.lower()
            if low == "max slew":
                current_kind = "slew"
            elif low in ("max capacitance", "max cap"):
                current_kind = "cap"
            elif low == "max fanout":
                current_kind = "fanout"
            elif "(VIOLATED)" in line:
                if current_kind == "slew":
                    slew_vio += 1
                elif current_kind == "cap":
                    cap_vio += 1
                elif current_kind == "fanout":
                    fanout_vio += 1

    # Parse report_power Total row
    int_p = sw_p = leak_p = tot_p = None
    pm = re.search(
        r"^Total\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
        r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
        r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
        r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        block,
        re.MULTILINE,
    )
    if pm:
        int_p = float(pm.group(1))
        sw_p = float(pm.group(2))
        leak_p = float(pm.group(3))
        tot_p = float(pm.group(4))

    area_um2 = None
    util_pct = None
    am = re.search(
        r"Design area\s+([+-]?\d+(?:\.\d+)?)\s+u\^2|Design area\s+([+-]?\d+(?:\.\d+)?)\s+um\^2\s+([+-]?\d+(?:\.\d+)?)%",
        block,
    )
    if am:
        if am.group(1):
            area_um2 = float(am.group(1))
        elif am.group(2):
            area_um2 = float(am.group(2))
            util_pct = float(am.group(3))

    inst_count = None
    std_count = None
    im = re.search(r"NEON_INSTANCE_COUNTS\s+(\d+)\s+(\d+)", block)
    if im:
        inst_count = int(im.group(1))
        std_count = int(im.group(2))

    return EcoMetrics(
        setup_wns_ns=wns_max,
        setup_tns_ns=tns_max,
        hold_wns_ns=wns_min,
        hold_tns_ns=tns_min,
        max_slew_violations=slew_vio,
        max_cap_violations=cap_vio,
        max_fanout_violations=fanout_vio,
        internal_power_w=int_p,
        switching_power_w=sw_p,
        leakage_power_w=leak_p,
        total_power_w=tot_p,
        instance_count=inst_count,
        stdcell_count=std_count,
        cell_area_um2=area_um2,
        utilization_pct=util_pct,
    )


def parse_local_remap_candidates(log_text: str) -> list[LocalRemapCandidate]:
    candidates: list[LocalRemapCandidate] = []
    for line in log_text.splitlines():
        if not line.startswith("NEON_REMAP_CANDIDATE "):
            continue
        payload = line[len("NEON_REMAP_CANDIDATE ") :].strip()
        parts = payload.split("|")
        if len(parts) < 9:
            continue
        try:
            candidates.append(
                LocalRemapCandidate(
                    instance=parts[0],
                    master=parts[1],
                    slack_ns=float(parts[2]),
                    wire_span_um=float(parts[3]),
                    fanout=int(parts[4]),
                    priority_score=float(parts[5]),
                    suggested_action=parts[6],
                    target_master=parts[7] or None,
                    applied=parts[8] == "1",
                )
            )
        except ValueError:
            continue
    return candidates


def parse_drc_violations(drc_report_path: str | Path) -> int | None:
    p = Path(drc_report_path)
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8", errors="replace")
    count = len(re.findall(r"^\s*violation type:", text, re.MULTILINE))
    return count if count or not text.strip() else None


def compute_eco_delta(before: EcoMetrics, after: EcoMetrics) -> EcoDelta:
    def _diff(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return round(b - a, 9)

    leak_delta = _diff(before.leakage_power_w, after.leakage_power_w)
    leak_pct: float | None = None
    if before.leakage_power_w and leak_delta is not None and before.leakage_power_w != 0.0:
        leak_pct = round(100.0 * leak_delta / before.leakage_power_w, 3)

    inst_delta = (
        (after.instance_count - before.instance_count)
        if (before.instance_count is not None and after.instance_count is not None)
        else None
    )
    return EcoDelta(
        setup_wns_ns=_diff(before.setup_wns_ns, after.setup_wns_ns),
        setup_tns_ns=_diff(before.setup_tns_ns, after.setup_tns_ns),
        hold_wns_ns=_diff(before.hold_wns_ns, after.hold_wns_ns),
        hold_tns_ns=_diff(before.hold_tns_ns, after.hold_tns_ns),
        max_slew_violations=after.max_slew_violations - before.max_slew_violations,
        max_cap_violations=after.max_cap_violations - before.max_cap_violations,
        max_fanout_violations=after.max_fanout_violations - before.max_fanout_violations,
        leakage_power_w=leak_delta,
        leakage_power_pct=leak_pct,
        total_power_w=_diff(before.total_power_w, after.total_power_w),
        instance_count=inst_delta,
        cell_area_um2=_diff(before.cell_area_um2, after.cell_area_um2),
    )


def run_eco(
    assets: RunAssets,
    out_dir: str | Path,
    config: EcoConfig | None = None,
    openroad_cmd: Sequence[str] | None = None,
) -> EcoReport:
    """Execute a real incremental `.odb` ECO in OpenROAD and emit an EcoReport."""
    cfg = config or EcoConfig()
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)

    tcl_text, artifacts = generate_eco_tcl(assets, odir, cfg)
    tcl_path = Path(artifacts["tcl"])
    tcl_path.write_text(tcl_text, encoding="utf-8")

    cmd = [*_resolve_openroad_cmd(openroad_cmd), "-no_init", "-exit", str(tcl_path)]
    def stamp(key):
        try:
            stat = Path(artifacts[key]).stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size

    previous = {key: stamp(key) for key in ("spef", "odb", "drc")}

    def fresh(key):
        current = stamp(key)
        # OpenROAD writes an empty DRC report for a clean detailed route.
        return current is not None and current != previous[key] and (key == "drc" or current[-1] > 0)

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=cfg.timeout_s,
        check=False,
    )
    wall_s = time.monotonic() - t0
    combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    (odir / f"{assets.design_name}.eco.log").write_text(combined_log, encoding="utf-8")

    before = parse_eco_phase_metrics(combined_log, "BEFORE")
    after = parse_eco_phase_metrics(combined_log, "AFTER")
    delta = compute_eco_delta(before, after)
    remap_candidates = parse_local_remap_candidates(combined_log)

    swaps_m = re.search(r"NEON_LEAKAGE_SWAPS\s+(\d+)", combined_log)
    leakage_swaps = int(swaps_m.group(1)) if swaps_m else 0

    spef_exists = fresh("spef")
    odb_exists = fresh("odb")
    drc_exists = fresh("drc")
    drc_count = parse_drc_violations(artifacts["drc"]) if drc_exists else None

    tool_error = re.search(r"^\[ERROR [^\n]+", combined_log, re.MULTILINE)
    error = None
    if tool_error:
        error = tool_error.group()
    elif proc.returncode:
        error = f"OpenROAD exited with code {proc.returncode}"
    elif "NEON_ECO_DONE" not in combined_log.splitlines():
        error = "OpenROAD did not emit NEON_ECO_DONE"
    elif not odb_exists:
        error = "OpenROAD did not produce a fresh nonempty ECO database"
    done_ok = error is None
    has_post_route_extraction = done_ok and not cfg.skip_detailed_route and spef_exists
    measurement_kind = "post_route_extracted" if has_post_route_extraction else "pre_route_estimate"

    notes: list[str] = []
    counts = re.search(r"NEON_ECO_NETS changed=(\d+) retained=(\d+)", combined_log)
    if counts:
        notes.append(
            f"Before routing, {counts[1]} signal nets selected for repair and "
            f"{counts[2]} preserved. Detailed routing may also fix neighboring DRCs."
        )
    if cfg.skip_detailed_route:
        notes.append("Detailed route skipped; metrics reflect global-route parasitics (pre_route_estimate).")
    elif not spef_exists:
        notes.append("OpenRCX SPEF was not produced; metrics downgraded to pre_route_estimate.")

    speedup: float | None = None
    fraction = None
    if done_ok and assets.full_pnr_wall_s and 0 < assets.full_pnr_wall_s < float("inf") and wall_s > 0:
        speedup = round(assets.full_pnr_wall_s / wall_s, 2)
        if has_post_route_extraction and drc_count == 0 and counts and int(counts[1]) > 0:
            fraction = wall_s / assets.full_pnr_wall_s

    report = EcoReport(
        design=assets.design_name,
        pdk=assets.pdk,
        corner=assets.corner,
        mode=cfg.mode,
        status="ok" if done_ok else "failed",
        measurement_kind=measurement_kind,
        model_kind="openroad_incremental_odb_eco",
        input_odb=assets.odb_path,
        output_odb=artifacts["odb"] if odb_exists else None,
        output_spef=artifacts["spef"] if spef_exists else None,
        output_drc=artifacts["drc"] if drc_exists else None,
        tcl_script_path=str(tcl_path),
        before=before,
        after=after,
        delta=delta,
        eco_wall_s=wall_s,
        full_pnr_wall_s=assets.full_pnr_wall_s,
        speedup_vs_full_pnr=speedup,
        drc_violations=drc_count,
        leakage_swaps_applied=leakage_swaps,
        local_remap_candidates=remap_candidates,
        notes=notes,
        error=error,
        selected_nets=int(counts[1]) if counts else None,
        retained_nets=int(counts[2]) if counts else None,
        turnaround_fraction=fraction,
        turnaround_under_10pct=fraction < 0.10 if fraction is not None else None,
    )

    json_path = odir / f"{assets.design_name}.eco.json"
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Incremental OpenROAD/OpenDB post-route .odb ECO engine."
    )
    p.add_argument("--run-dir", help="LibreLane run directory (auto-discovers .odb/.sdc/.lib/RCX).")
    p.add_argument("--odb", help="Explicit input .odb path (overrides --run-dir discovery).")
    p.add_argument("--sdc", help="Explicit input .sdc path.")
    p.add_argument("--lib", action="append", default=[], help="Explicit Liberty .lib path (repeatable).")
    p.add_argument("--spef", help="Optional baseline post-route .spef path.")
    p.add_argument("--rcx-rules", help="OpenRCX extraction rules file path.")
    p.add_argument("--design", help="Design name (when not using --run-dir).")
    p.add_argument("--pdk", default="sky130A", help="PDK name (when not using --run-dir).")
    p.add_argument("--rt-min-layer", help="Minimum signal routing layer.")
    p.add_argument("--rt-max-layer", help="Maximum signal routing layer.")
    p.add_argument("--corner", default="ss", help="Corner selector for --run-dir (ss|tt|ff|auto).")
    p.add_argument("--mode", choices=VALID_MODES, default="all", help="ECO mode to execute.")
    p.add_argument("--out-dir", help="Output directory (never writes inside asic/).")
    p.add_argument("--slew-margin", type=float, default=15.0, help="repair_design -slew_margin (%%).")
    p.add_argument("--cap-margin", type=float, default=10.0, help="repair_design -cap_margin (%%).")
    p.add_argument("--setup-margin", type=float, default=0.0, help="repair_timing -setup_margin (ns).")
    p.add_argument("--hold-margin", type=float, default=0.0, help="repair_timing -hold_margin (ns).")
    p.add_argument("--recover-power", type=int, default=20, help="repair_timing -recover_power (%%).")
    p.add_argument(
        "--skip-detailed-route",
        action="store_true",
        help="Skip detailed_route + OpenRCX (fast pre_route_estimate mode).",
    )
    p.add_argument("--timeout", type=int, default=600, help="OpenROAD timeout in seconds.")
    p.add_argument("--json-out", help="Optional additional path to write JSON report.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.run_dir:
        assets = discover_run_assets(args.run_dir, corner=args.corner)
        if args.odb:
            assets.odb_path = str(Path(args.odb).resolve())
        if args.sdc:
            assets.sdc_path = str(Path(args.sdc).resolve())
        if args.lib:
            assets.liberty_paths = [str(Path(x).resolve()) for x in args.lib]
        if args.spef:
            assets.spef_path = str(Path(args.spef).resolve())
        if args.rcx_rules:
            assets.rcx_rules_path = str(Path(args.rcx_rules).resolve())
        if args.rt_min_layer:
            assets.rt_min_layer = args.rt_min_layer
        if args.rt_max_layer:
            assets.rt_max_layer = args.rt_max_layer
    else:
        if not (args.odb and args.sdc and args.lib):
            parser.error("Provide --run-dir, or all of --odb, --sdc, and --lib.")
        design = args.design or Path(args.odb).stem
        assets = RunAssets(
            design_name=design,
            pdk=args.pdk,
            std_cell_library="custom",
            odb_path=str(Path(args.odb).resolve()),
            sdc_path=str(Path(args.sdc).resolve()),
            liberty_paths=[str(Path(x).resolve()) for x in args.lib],
            spef_path=str(Path(args.spef).resolve()) if args.spef else None,
            rcx_rules_path=str(Path(args.rcx_rules).resolve()) if args.rcx_rules else None,
            corner=args.corner,
            rt_min_layer=args.rt_min_layer,
            rt_max_layer=args.rt_max_layer,
        )

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else REPO_ROOT / "build" / "eco" / f"{assets.design_name}_{args.mode}"
    )
    cfg = EcoConfig(
        mode=args.mode,
        slew_margin_pct=args.slew_margin,
        cap_margin_pct=args.cap_margin,
        setup_margin_ns=args.setup_margin,
        hold_margin_ns=args.hold_margin,
        recover_power_pct=args.recover_power,
        skip_detailed_route=args.skip_detailed_route,
        timeout_s=args.timeout,
    )
    report = run_eco(assets, out_dir=out_dir, config=cfg)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
