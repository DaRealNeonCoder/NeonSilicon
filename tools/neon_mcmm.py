#!/usr/bin/env python3
"""Multi-Corner Multi-Mode (MCMM) OpenSTA, SDC hard-gate linter, OCV/POCV & SI crosstalk.

Wraps real OpenSTA (``asic/librelane.sh sta``) and OpenROAD OpenRCX
(``asic/librelane.sh openroad``) to provide:
1. Multi-corner (PVT x RC) x multi-mode (``func``, ``scan_shift``, ``scan_capture``)
   static timing & power sweeps.
2. Hard-gate SDC linting via OpenSTA ``check_setup -verbose`` (with compatible
   parsing for PrimeTime ``check_timing -verbose`` output).
3. OCV / AOCV / POCV derating: detects LVF sigma tables in Liberty files and
   enables ``set_pocv_sigma_factor`` when present, or applies calibrated
   ``set_timing_derate -early/-late`` when LVF is absent.
4. Coupled-capacitance SI crosstalk extraction via OpenROAD OpenRCX
   (``extract_parasitics -coupling_threshold 0.01``) and Miller-effect
   victim/aggressor delta-delay analysis from the extracted coupled SPEF.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

try:
    from tools.neon_vcd_power import parse_opensta_power_report
except ImportError:  # pragma: no cover
    from neon_vcd_power import parse_opensta_power_report  # type: ignore[no-redef]


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CornerSpec:
    name: str
    pvt: str
    rc: str
    liberty_paths: list[str]
    spef_path: str
    voltage_v: float | None = None
    temp_c: float | None = None
    early_derate: float = 0.95
    late_derate: float = 1.05
    pocv_sigma: float | None = None
    has_lvf: bool = False


@dataclass
class ModeSpec:
    name: str
    sdc_path: str
    case_analysis: dict[str, str] = field(default_factory=dict)
    extra_tcl: list[str] = field(default_factory=list)


@dataclass
class SdcLintResult:
    passed: bool
    unconstrained_endpoints: list[str] = field(default_factory=list)
    no_clock_registers: list[str] = field(default_factory=list)
    no_input_delay_ports: list[str] = field(default_factory=list)
    no_output_delay_ports: list[str] = field(default_factory=list)
    multiple_clock_pins: list[str] = field(default_factory=list)
    combinational_loops: list[str] = field(default_factory=list)
    unexpanded_generated_clocks: list[str] = field(default_factory=list)
    total_violations: int = 0
    hard_gate_violations: int = 0
    raw_output: str = ""


@dataclass
class ScenarioResult:
    corner: str
    mode: str
    pvt: str
    rc: str
    wns_max_ns: float | None
    tns_max_ns: float | None
    wns_min_ns: float | None
    tns_min_ns: float | None
    setup_passed: bool
    hold_passed: bool
    ocv_mode: str
    early_derate: float
    late_derate: float
    pocv_sigma: float | None
    internal_power_mw: float | None = None
    switching_power_mw: float | None = None
    leakage_power_mw: float | None = None
    total_power_mw: float | None = None
    sdc_lint: SdcLintResult = field(default_factory=lambda: SdcLintResult(passed=True))
    tcl_script_path: str = ""


@dataclass
class CouplingVictimReport:
    victim_net: str
    ground_cap_ff: float
    coupling_cap_ff: float
    coupling_ratio: float
    net_res_ohm: float
    miller_delta_delay_ps: float
    top_aggressors: list[dict[str, object]] = field(default_factory=list)


@dataclass
class CrosstalkReport:
    spef_path: str
    coupling_threshold_ff: float
    total_nets: int
    coupled_nets: int
    total_coupling_caps: int
    max_coupling_ratio: float
    max_delta_delay_ps: float
    top_victims: list[CouplingVictimReport] = field(default_factory=list)
    opensta_native_si_supported: bool = False
    notes: list[str] = field(default_factory=list)
    measurement_kind: str = "post_route_extracted"
    model_kind: str = "openrcx_coupled_spef_miller_si"


@dataclass
class McmmReport:
    top_module: str
    netlist_path: str
    scenarios: list[ScenarioResult]
    worst_setup_wns_ns: float | None
    worst_hold_wns_ns: float | None
    worst_setup_scenario: str | None
    worst_hold_scenario: str | None
    sdc_hard_gate_passed: bool
    timing_passed: bool
    overall_status: str
    crosstalk: CrosstalkReport | None = None
    measurement_kind: str = "post_route_extracted"
    model_kind: str = "opensta_mcmm"


def _resolve_tool_cmd(tool: str, override: Sequence[str] | None = None) -> list[str]:
    if override:
        return list(override)
    librelane_sh = REPO_ROOT / "asic" / "librelane.sh"
    if librelane_sh.exists():
        return [str(librelane_sh), tool]
    found = shutil.which(tool)
    if found:
        return [found]
    raise FileNotFoundError(
        f"{tool} executable not found (checked asic/librelane.sh and PATH)."
    )


def detect_lvf_in_liberty(liberty_paths: Sequence[str | Path]) -> bool:
    """Return True if any Liberty file contains LVF/POCV sigma tables."""
    lvf_markers = ("ocv_sigma_cell_rise", "ocv_sigma_cell_fall", "ocv_sigma_rise_transition", "pocv_table")
    for p in liberty_paths:
        path = Path(p)
        if not path.is_file():
            continue
        # Scan in chunks so large .lib files are handled quickly without loading all in RAM
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for chunk in iter(lambda: fh.read(131072), ""):
                if any(m in chunk for m in lvf_markers):
                    return True
    return False


_SECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"unconstrained\s+endpoints?", re.IGNORECASE), "unconstrained_endpoints"),
    (re.compile(r"registers?\s+with\s+no\s+clock|no_clock", re.IGNORECASE), "no_clock_registers"),
    (re.compile(r"no\s+input\s+delay|no_input_delay|missing\s+set_input_delay", re.IGNORECASE), "no_input_delay_ports"),
    (re.compile(r"no\s+output\s+delay|no_output_delay|missing\s+set_output_delay", re.IGNORECASE), "no_output_delay_ports"),
    (re.compile(r"multiple\s+clocks?|multiple_clock", re.IGNORECASE), "multiple_clock_pins"),
    (re.compile(r"combinational\s+loops?|timing\s+loops?", re.IGNORECASE), "combinational_loops"),
    (re.compile(r"generated\s+clocks?", re.IGNORECASE), "unexpanded_generated_clocks"),
]


def parse_sdc_lint(output: str, strict_io_delays: bool = False) -> SdcLintResult:
    """Parse OpenSTA ``check_setup -verbose`` or PrimeTime ``check_timing -verbose``.

    Hard-gate violations always fail on:
    - unconstrained endpoints
    - unclocked registers (no_clock)
    - combinational loops
    - unexpanded generated clocks
    If ``strict_io_delays=True``, missing input/output delays also fail the gate.
    """
    buckets: dict[str, list[str]] = {
        "unconstrained_endpoints": [],
        "no_clock_registers": [],
        "no_input_delay_ports": [],
        "no_output_delay_ports": [],
        "multiple_clock_pins": [],
        "combinational_loops": [],
        "unexpanded_generated_clocks": [],
    }

    current_bucket: str | None = None
    in_section = False

    for raw in output.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("==="):
            if "CHECK_SETUP" in stripped or "CHECK_TIMING" in stripped:
                in_section = True
                current_bucket = None
                continue
            elif in_section:
                # Next report marker ends the check_setup block
                break
        if stripped.startswith("Warning:") or stripped.startswith("Information:"):
            matched_bucket = None
            for pat, bname in _SECTION_PATTERNS:
                if pat.search(stripped):
                    matched_bucket = bname
                    break
            if matched_bucket:
                current_bucket = matched_bucket
                # Some messages report count inline without listing items if non-verbose
                continue
            else:
                current_bucket = None
                continue

        # Also recognize bare section headers from PrimeTime / OpenSTA verbose output
        matched_header = None
        for pat, bname in _SECTION_PATTERNS:
            if pat.search(stripped) and (
                stripped.endswith(":")
                or "found" in stripped.lower()
                or "following" in stripped.lower()
                or "has no" in stripped.lower()
            ):
                matched_header = bname
                break
        if matched_header:
            current_bucket = matched_header
            continue

        if current_bucket is not None:
            if stripped.startswith("---") or stripped.startswith("Group") or stripped.startswith("worst slack"):
                current_bucket = None
                continue
            # Indented or bulleted object name (pin, port, net, register)
            if raw.startswith((" ", "\t")) or "/" in stripped or re.match(r"^[A-Za-z_\\][A-Za-z0-9_/\[\]\.\\:-]*$", stripped):
                item = stripped.lstrip("-* ").strip()
                if item and not item.lower().startswith("note:"):
                    buckets[current_bucket].append(item)

    hard_count = (
        len(buckets["unconstrained_endpoints"])
        + len(buckets["no_clock_registers"])
        + len(buckets["combinational_loops"])
        + len(buckets["unexpanded_generated_clocks"])
    )
    if strict_io_delays:
        hard_count += len(buckets["no_input_delay_ports"]) + len(buckets["no_output_delay_ports"])

    total_count = sum(len(v) for v in buckets.values())
    return SdcLintResult(
        passed=(hard_count == 0),
        unconstrained_endpoints=buckets["unconstrained_endpoints"],
        no_clock_registers=buckets["no_clock_registers"],
        no_input_delay_ports=buckets["no_input_delay_ports"],
        no_output_delay_ports=buckets["no_output_delay_ports"],
        multiple_clock_pins=buckets["multiple_clock_pins"],
        combinational_loops=buckets["combinational_loops"],
        unexpanded_generated_clocks=buckets["unexpanded_generated_clocks"],
        total_violations=total_count,
        hard_gate_violations=hard_count,
        raw_output=output,
    )


_SLACK_RE = re.compile(r"^worst\s+slack\s+(max|min)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_TNS_RE = re.compile(r"^tns\s+(max|min)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def parse_sta_timing_metrics(output: str) -> dict[str, float | None]:
    """Parse ``report_worst_slack`` and ``report_tns`` output from OpenSTA."""
    res: dict[str, float | None] = {
        "wns_max_ns": None,
        "wns_min_ns": None,
        "tns_max_ns": None,
        "tns_min_ns": None,
    }
    for raw in output.splitlines():
        line = raw.strip()
        m = _SLACK_RE.match(line)
        if m:
            res[f"wns_{m.group(1)}_ns"] = float(m.group(2))
            continue
        m2 = _TNS_RE.match(line)
        if m2:
            res[f"tns_{m2.group(1)}_ns"] = float(m2.group(2))
    return res


def build_scenario_tcl(
    top_module: str,
    netlist_path: str | Path,
    corner: CornerSpec,
    mode: ModeSpec,
    include_power: bool = True,
) -> tuple[str, str]:
    """Generate OpenSTA Tcl for a single (corner, mode) scenario.

    Returns ``(tcl_text, ocv_mode)``.
    """
    lines = [
        f"# Auto-generated by tools/neon_mcmm.py — corner={corner.name} mode={mode.name}",
    ]
    for lib in corner.liberty_paths:
        lines.append(f"read_liberty {{{Path(lib).resolve()}}}")
    lines.append(f"read_verilog {{{Path(netlist_path).resolve()}}}")
    lines.append(f"link_design {top_module}")
    if corner.spef_path:
        lines.append(f"read_spef {{{Path(corner.spef_path).resolve()}}}")
    if mode.sdc_path:
        lines.append(f"read_sdc {{{Path(mode.sdc_path).resolve()}}}")

    # Mode-specific case analysis (e.g. scan_shift / scan_capture)
    for pin_or_port, val in mode.case_analysis.items():
        lines.append(
            f"set _ca [get_ports -quiet {{{pin_or_port}}}]\n"
            f"if {{[llength $_ca] == 0}} {{ set _ca [get_pins -quiet {{{pin_or_port}}}] }}\n"
            f"if {{[llength $_ca] > 0}} {{ set_case_analysis {val} $_ca }}"
        )
    for extra in mode.extra_tcl:
        lines.append(extra)

    # OCV / POCV
    has_lvf = corner.has_lvf or detect_lvf_in_liberty(corner.liberty_paths)
    if has_lvf and corner.pocv_sigma is not None:
        ocv_mode = "pocv_lvf"
        lines.append(f"set_pocv_sigma_factor {corner.pocv_sigma:.3f}")
    elif corner.early_derate != 1.0 or corner.late_derate != 1.0:
        ocv_mode = "calibrated_ocv_derate"
        lines.append(f"set_timing_derate -early {corner.early_derate:.4f}")
        lines.append(f"set_timing_derate -late {corner.late_derate:.4f}")
    else:
        ocv_mode = "none"

    lines.append('puts "=== CHECK_SETUP ==="')
    lines.append(
        "check_setup -verbose -no_input_delay -no_output_delay "
        "-multiple_clock -no_clock -unconstrained_endpoints -loops -generated_clocks"
    )
    lines.append('puts "=== TIMING_METRICS ==="')
    lines.append("report_worst_slack -max")
    lines.append("report_worst_slack -min")
    lines.append("report_tns -max")
    lines.append("report_tns -min")

    if include_power:
        lines.append('puts "=== REPORT_POWER ==="')
        lines.append("report_power -digits 6")

    return "\n".join(lines) + "\n", ocv_mode


def _find_pdk_liberty(pdk: str, pvt_tag: str) -> Path | None:
    """Locate a standard-cell Liberty file for ``pdk`` and corner tag (e.g. tt_025C_1v80)."""
    home = Path.home()
    roots = [home / ".ciel" / "ciel", home / "tools" / "pdk"]
    patterns = []
    if pdk.startswith("sky130"):
        patterns.append(f"*sky130_fd_sc_hd__{pvt_tag}.lib")
    elif pdk.startswith("gf180mcu"):
        patterns.append(f"*gf180mcu_fd_sc_mcu7t5v0__{pvt_tag}.lib")
    else:
        patterns.append(f"*{pvt_tag}.lib")

    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            matches = sorted(root.rglob(pat))
            if matches:
                # Prefer matching exact pdk variant directory if present
                for m in matches:
                    if pdk in m.parts:
                        return m
                return matches[0]
    return None


def discover_run_corners(
    run_dir: str | Path,
    pdk: str | None = None,
    early_derate: float = 0.95,
    late_derate: float = 1.05,
    max_corners: int | None = None,
) -> tuple[str, Path, Path, list[CornerSpec]]:
    """Discover top module, netlist, SDC, and PVT x RC corners from a LibreLane run dir."""
    rdir = Path(run_dir).resolve()
    final_dir = rdir / "final" if (rdir / "final").is_dir() else rdir

    nl_files = sorted((final_dir / "nl").glob("*.nl.v"))
    if not nl_files:
        raise FileNotFoundError(f"No .nl.v netlist found under {final_dir / 'nl'}")
    netlist_path = nl_files[0]
    top_module = netlist_path.name[: -len(".nl.v")]

    sdc_files = sorted((final_dir / "sdc").glob("*.sdc"))
    if not sdc_files:
        raise FileNotFoundError(f"No .sdc file found under {final_dir / 'sdc'}")
    sdc_path = sdc_files[0]

    # Infer PDK from corner names in final/lib/ if not specified
    lib_dir = final_dir / "lib"
    corner_dirs = sorted([d.name for d in lib_dir.iterdir() if d.is_dir()]) if lib_dir.is_dir() else []
    if pdk is None:
        if any("5v00" in c or "4v50" in c or "5v50" in c for c in corner_dirs):
            pdk = "gf180mcuD"
        else:
            pdk = "sky130A"

    corners: list[CornerSpec] = []
    for cname in corner_dirs:
        parts = cname.split("_", 1)
        if len(parts) != 2 or parts[0] not in ("min", "nom", "max"):
            continue
        rc, pvt = parts[0], parts[1]
        spef_candidates = sorted((final_dir / "spef" / rc).glob("*.spef"))
        if not spef_candidates:
            continue
        lib_path = _find_pdk_liberty(pdk, pvt)
        if lib_path is None:
            continue
        v_match = re.search(r"(\d+)v(\d+)", pvt)
        voltage = float(f"{v_match.group(1)}.{v_match.group(2)}") if v_match else None
        t_match = re.search(r"(n?)(\d+)C", pvt)
        temp = (-float(t_match.group(2)) if t_match.group(1) == "n" else float(t_match.group(2))) if t_match else None
        corners.append(
            CornerSpec(
                name=cname,
                pvt=pvt,
                rc=rc,
                liberty_paths=[str(lib_path)],
                spef_path=str(spef_candidates[0]),
                voltage_v=voltage,
                temp_c=temp,
                early_derate=early_derate,
                late_derate=late_derate,
                has_lvf=detect_lvf_in_liberty([lib_path]),
            )
        )
        if max_corners is not None and len(corners) >= max_corners:
            break

    return top_module, netlist_path, sdc_path, corners


def build_default_modes(sdc_path: str | Path, mode_names: Sequence[str] = ("func",)) -> list[ModeSpec]:
    """Create standard MCMM mode specs (``func``, ``scan_shift``, ``scan_capture``)."""
    modes: list[ModeSpec] = []
    for m in mode_names:
        if m == "func":
            modes.append(ModeSpec(name="func", sdc_path=str(sdc_path), case_analysis={"scan_en": "0", "test_mode": "0"}))
        elif m == "scan_shift":
            modes.append(ModeSpec(name="scan_shift", sdc_path=str(sdc_path), case_analysis={"scan_en": "1", "test_mode": "1"}))
        elif m == "scan_capture":
            modes.append(ModeSpec(name="scan_capture", sdc_path=str(sdc_path), case_analysis={"scan_en": "0", "test_mode": "1"}))
        else:
            modes.append(ModeSpec(name=m, sdc_path=str(sdc_path)))
    return modes


def run_mcmm(
    top_module: str,
    netlist_path: str | Path,
    corners: Sequence[CornerSpec],
    modes: Sequence[ModeSpec],
    strict_io_delays: bool = False,
    sta_cmd: Sequence[str] | None = None,
    workdir: str | Path | None = None,
    timeout_s: int = 180,
) -> McmmReport:
    """Execute OpenSTA across all (corner x mode) scenarios and aggregate signoff status."""
    if not corners or not modes:
        return McmmReport(
            top_module=top_module,
            netlist_path=str(netlist_path),
            scenarios=[],
            worst_setup_wns_ns=None,
            worst_hold_wns_ns=None,
            worst_setup_scenario=None,
            worst_hold_scenario=None,
            sdc_hard_gate_passed=False,
            timing_passed=False,
            overall_status="INCOMPLETE",
        )

    cmd_base = _resolve_tool_cmd("sta", sta_cmd)
    if workdir is not None:
        out_dir = Path(workdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="neon_mcmm_")
        out_dir = Path(cleanup.name)

    scenarios: list[ScenarioResult] = []
    try:
        for corner in corners:
            for mode in modes:
                tcl_text, ocv_mode = build_scenario_tcl(
                    top_module=top_module,
                    netlist_path=netlist_path,
                    corner=corner,
                    mode=mode,
                )
                tcl_path = out_dir / f"{top_module}_{corner.name}_{mode.name}.tcl"
                tcl_path.write_text(tcl_text, encoding="utf-8")

                proc = subprocess.run(
                    [*cmd_base, "-no_splash", "-exit", str(tcl_path)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"OpenSTA failed on {corner.name}/{mode.name} (rc={proc.returncode}):\n"
                        f"{combined[-2000:]}"
                    )

                sdc_lint = parse_sdc_lint(combined, strict_io_delays=strict_io_delays)
                timing = parse_sta_timing_metrics(combined)
                try:
                    pwr = parse_opensta_power_report(combined)
                    int_mw = round(float(pwr["internal_w"]) * 1e3, 6)
                    sw_mw = round(float(pwr["switching_w"]) * 1e3, 6)
                    lk_mw = round(float(pwr["leakage_w"]) * 1e3, 6)
                    tot_mw = round(float(pwr["total_w"]) * 1e3, 6)
                except ValueError:
                    int_mw = sw_mw = lk_mw = tot_mw = None

                wns_max = timing["wns_max_ns"]
                wns_min = timing["wns_min_ns"]
                scenarios.append(
                    ScenarioResult(
                        corner=corner.name,
                        mode=mode.name,
                        pvt=corner.pvt,
                        rc=corner.rc,
                        wns_max_ns=wns_max,
                        tns_max_ns=timing["tns_max_ns"],
                        wns_min_ns=wns_min,
                        tns_min_ns=timing["tns_min_ns"],
                        setup_passed=(wns_max is not None and wns_max >= 0.0),
                        hold_passed=(wns_min is not None and wns_min >= 0.0),
                        ocv_mode=ocv_mode,
                        early_derate=corner.early_derate,
                        late_derate=corner.late_derate,
                        pocv_sigma=corner.pocv_sigma,
                        internal_power_mw=int_mw,
                        switching_power_mw=sw_mw,
                        leakage_power_mw=lk_mw,
                        total_power_mw=tot_mw,
                        sdc_lint=sdc_lint,
                        tcl_script_path=str(tcl_path) if workdir is not None else "",
                    )
                )
    finally:
        if cleanup is not None:
            cleanup.cleanup()

    setup_vals = [(s.wns_max_ns, f"{s.corner}:{s.mode}") for s in scenarios if s.wns_max_ns is not None]
    hold_vals = [(s.wns_min_ns, f"{s.corner}:{s.mode}") for s in scenarios if s.wns_min_ns is not None]
    worst_setup_wns, worst_setup_sc = min(setup_vals, key=lambda x: x[0]) if setup_vals else (None, None)
    worst_hold_wns, worst_hold_sc = min(hold_vals, key=lambda x: x[0]) if hold_vals else (None, None)

    sdc_ok = all(s.sdc_lint.passed for s in scenarios)
    timing_ok = all(s.setup_passed and s.hold_passed for s in scenarios)
    overall = "PASS" if (sdc_ok and timing_ok) else "FAIL"

    return McmmReport(
        top_module=top_module,
        netlist_path=str(netlist_path),
        scenarios=scenarios,
        worst_setup_wns_ns=worst_setup_wns,
        worst_hold_wns_ns=worst_hold_wns,
        worst_setup_scenario=worst_setup_sc,
        worst_hold_scenario=worst_hold_sc,
        sdc_hard_gate_passed=sdc_ok,
        timing_passed=timing_ok,
        overall_status=overall,
    )


# ---------------------------------------------------------------------------
# Coupled-capacitance SI Crosstalk (OpenROAD OpenRCX + Miller delta-delay)
# ---------------------------------------------------------------------------

def build_coupled_rcx_tcl(
    odb_path: str | Path,
    rules_path: str | Path,
    out_spef_path: str | Path,
    coupling_threshold_ff: float = 0.01,
    cc_model: int = 10,
) -> str:
    """Build OpenROAD OpenRCX Tcl to extract coupled-cap parasitics to SPEF."""
    return "\n".join(
        [
            "# Auto-generated by tools/neon_mcmm.py — OpenRCX coupled-cap extraction",
            f"read_db {{{Path(odb_path).resolve()}}}",
            "define_process_corner -ext_model_index 0 X",
            f"extract_parasitics -ext_model_file {{{Path(rules_path).resolve()}}} "
            f"-coupling_threshold {coupling_threshold_ff} -cc_model {cc_model} -context_depth 5",
            f"write_spef {{{Path(out_spef_path).resolve()}}}",
        ]
    ) + "\n"


def parse_coupled_spef(
    spef_text: str,
    spef_path: str = "<memory>",
    coupling_threshold_ff: float = 0.01,
    driver_res_ohm: float = 500.0,
    miller_factor: float = 2.0,
    top_n: int = 20,
    measurement_kind: str = "post_route_extracted",
) -> CrosstalkReport:
    """Parse IEEE 1481 SPEF coupling capacitances and compute Miller SI delta-delay.

    In IEEE 1481 SPEF:
    - ``*C_UNIT 1 PF`` (or FF) defines capacitance units.
    - ``*R_UNIT 1 OHM`` (or KOHM) defines resistance units.
    - Grounded cap inside ``*CAP``: ``<id> <node> <val>`` (3 tokens).
    - Coupling cap inside ``*CAP``: ``<id> <node1> <node2> <val>`` (4 tokens).

    For each victim net, computes:
    - ``C_gnd`` (fF) and ``C_cc`` (fF)
    - ``coupling_ratio = C_cc / (C_gnd + C_cc)``
    - ``miller_delta_delay_ps = miller_factor * (driver_res_ohm + 0.5 * R_net) * C_cc_fF * 1e-3``
      (since ``Ohm * fF = 1e-15 s = 1e-3 ps``).
    """
    c_scale_to_ff = 1000.0  # default 1 PF = 1000 fF
    r_scale_to_ohm = 1.0    # default 1 OHM
    name_map: dict[str, str] = {}

    section = ""
    cur_net = ""
    net_gnd_ff: dict[str, float] = {}
    net_cc_ff: dict[str, float] = {}
    net_res_ohm: dict[str, float] = {}
    net_aggressors: dict[str, dict[str, float]] = {}
    total_cc_entries = 0

    def _resolve_name(tok: str) -> str:
        base = tok.split(":")[0]
        return name_map.get(base, base)

    for raw in spef_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("*C_UNIT"):
            parts = line.split()
            if len(parts) >= 3:
                mult = float(parts[1])
                unit = parts[2].upper()
                if unit == "PF":
                    c_scale_to_ff = mult * 1000.0
                elif unit == "FF":
                    c_scale_to_ff = mult
                elif unit == "NF":
                    c_scale_to_ff = mult * 1e6
            continue
        if line.startswith("*R_UNIT"):
            parts = line.split()
            if len(parts) >= 3:
                mult = float(parts[1])
                unit = parts[2].upper()
                if unit == "KOHM":
                    r_scale_to_ohm = mult * 1000.0
                elif unit == "OHM":
                    r_scale_to_ohm = mult
            continue
        if line == "*NAME_MAP":
            section = "NAME_MAP"
            continue
        if line.startswith("*D_NET"):
            parts = line.split()
            if len(parts) >= 2:
                cur_net = _resolve_name(parts[1])
                net_gnd_ff.setdefault(cur_net, 0.0)
                net_cc_ff.setdefault(cur_net, 0.0)
                net_res_ohm.setdefault(cur_net, 0.0)
                net_aggressors.setdefault(cur_net, {})
            section = "D_NET"
            continue
        if line == "*CAP":
            section = "CAP"
            continue
        if line == "*RES":
            section = "RES"
            continue
        if line in ("*CONN", "*END"):
            section = ""
            continue
        if line.startswith("*"):
            if section == "NAME_MAP":
                parts = line.split(None, 1)
                if len(parts) == 2:
                    name_map[parts[0]] = parts[1].strip()
            continue

        if section == "CAP" and cur_net:
            parts = line.split()
            if len(parts) == 3:
                try:
                    c_ff = float(parts[2]) * c_scale_to_ff
                    net_gnd_ff[cur_net] = net_gnd_ff.get(cur_net, 0.0) + c_ff
                except ValueError:
                    pass
            elif len(parts) == 4:
                try:
                    c_ff = float(parts[3]) * c_scale_to_ff
                    n1 = _resolve_name(parts[1])
                    n2 = _resolve_name(parts[2])
                    agg = n2 if n1 == cur_net else n1
                    net_cc_ff[cur_net] = net_cc_ff.get(cur_net, 0.0) + c_ff
                    net_aggressors.setdefault(cur_net, {})
                    net_aggressors[cur_net][agg] = net_aggressors[cur_net].get(agg, 0.0) + c_ff
                    total_cc_entries += 1
                except ValueError:
                    pass
        elif section == "RES" and cur_net:
            parts = line.split()
            if len(parts) == 4:
                try:
                    net_res_ohm[cur_net] = net_res_ohm.get(cur_net, 0.0) + float(parts[3]) * r_scale_to_ohm
                except ValueError:
                    pass

    victims: list[CouplingVictimReport] = []
    for net, c_cc in net_cc_ff.items():
        if c_cc <= 0.0:
            continue
        c_gnd = net_gnd_ff.get(net, 0.0)
        tot_c = c_gnd + c_cc
        ratio = c_cc / tot_c if tot_c > 0 else 0.0
        r_net = net_res_ohm.get(net, 0.0)
        r_eff = driver_res_ohm + 0.5 * r_net
        # Ohm * fF * 1e-3 = ps
        delta_ps = miller_factor * r_eff * c_cc * 1e-3
        aggs = sorted(net_aggressors.get(net, {}).items(), key=lambda kv: kv[1], reverse=True)[:5]
        victims.append(
            CouplingVictimReport(
                victim_net=net,
                ground_cap_ff=round(c_gnd, 4),
                coupling_cap_ff=round(c_cc, 4),
                coupling_ratio=round(ratio, 4),
                net_res_ohm=round(r_net, 3),
                miller_delta_delay_ps=round(delta_ps, 4),
                top_aggressors=[
                    {"aggressor_net": a, "coupling_cap_ff": round(val, 4)} for a, val in aggs
                ],
            )
        )

    victims.sort(key=lambda v: v.miller_delta_delay_ps, reverse=True)
    max_ratio = max((v.coupling_ratio for v in victims), default=0.0)
    max_delta = max((v.miller_delta_delay_ps for v in victims), default=0.0)

    notes = [
        "OpenSTA in this LibreLane build does not expose native report_aggressors/SI delay commands; "
        "coupling capacitances are extracted by OpenROAD OpenRCX (extract_parasitics -coupling_threshold) "
        "and Miller-effect delta-delay is computed from extracted C_cc and R_eff."
    ]

    return CrosstalkReport(
        spef_path=spef_path,
        coupling_threshold_ff=coupling_threshold_ff,
        total_nets=len(net_gnd_ff),
        coupled_nets=len(victims),
        total_coupling_caps=total_cc_entries,
        max_coupling_ratio=round(max_ratio, 4),
        max_delta_delay_ps=round(max_delta, 4),
        top_victims=victims[:top_n],
        opensta_native_si_supported=False,
        notes=notes,
        measurement_kind=measurement_kind,
        model_kind="openrcx_coupled_spef_miller_si",
    )


def run_crosstalk_analysis(
    odb_path: str | Path | None = None,
    rules_path: str | Path | None = None,
    spef_path: str | Path | None = None,
    coupling_threshold_ff: float = 0.01,
    cc_model: int = 10,
    openroad_cmd: Sequence[str] | None = None,
    workdir: str | Path | None = None,
    timeout_s: int = 180,
) -> CrosstalkReport:
    """Extract coupled SPEF with OpenROAD OpenRCX (if ``odb_path`` given) and analyze SI crosstalk."""
    if spef_path is not None and odb_path is None:
        text = Path(spef_path).read_text(encoding="utf-8", errors="replace")
        return parse_coupled_spef(
            text,
            spef_path=str(spef_path),
            coupling_threshold_ff=coupling_threshold_ff,
        )

    if odb_path is None or rules_path is None:
        raise ValueError("Provide either spef_path or both odb_path and rules_path.")

    cmd_base = _resolve_tool_cmd("openroad", openroad_cmd)
    if workdir is not None:
        out_dir = Path(workdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="neon_xtalk_")
        out_dir = Path(cleanup.name)

    try:
        out_spef = out_dir / f"{Path(odb_path).stem}_coupled.spef"
        tcl_path = out_dir / f"{Path(odb_path).stem}_rcx_coupled.tcl"
        tcl_text = build_coupled_rcx_tcl(
            odb_path=odb_path,
            rules_path=rules_path,
            out_spef_path=out_spef,
            coupling_threshold_ff=coupling_threshold_ff,
            cc_model=cc_model,
        )
        tcl_path.write_text(tcl_text, encoding="utf-8")
        proc = subprocess.run(
            [*cmd_base, "-no_init", "-exit", str(tcl_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not out_spef.exists():
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            raise RuntimeError(
                f"OpenROAD OpenRCX coupled extraction failed (rc={proc.returncode}):\n{combined[-2000:]}"
            )
        spef_text = out_spef.read_text(encoding="utf-8", errors="replace")
        return parse_coupled_spef(
            spef_text,
            spef_path=str(out_spef) if workdir is not None else f"<extracted:{Path(odb_path).name}>",
            coupling_threshold_ff=coupling_threshold_ff,
        )
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NeonSilicon MCMM OpenSTA, SDC hard-gate linter, OCV/POCV & SI crosstalk."
    )
    parser.add_argument("--run-dir", default="", help="LibreLane run directory (auto-discovers corners)")
    parser.add_argument("--pdk", default=None, help="PDK override (e.g. sky130A, gf180mcuD)")
    parser.add_argument("--modes", default="func", help="Comma-separated modes (e.g. func,scan_shift,scan_capture)")
    parser.add_argument("--max-corners", type=int, default=None, help="Limit number of discovered corners")
    parser.add_argument("--ocv-early", type=float, default=0.95, help="Early OCV derate (default 0.95)")
    parser.add_argument("--ocv-late", type=float, default=1.05, help="Late OCV derate (default 1.05)")
    parser.add_argument("--strict-io-delays", action="store_true", help="Fail SDC gate on missing I/O delays")
    parser.add_argument("--crosstalk-odb", default="", help="Optional .odb for OpenRCX coupled-cap SI extraction")
    parser.add_argument("--rcx-rules", default="", help="OpenRCX rules file for --crosstalk-odb")
    parser.add_argument("--crosstalk-spef", default="", help="Optional existing coupled .spef to analyze")
    parser.add_argument("--coupling-threshold", type=float, default=0.01, help="Coupling threshold in fF")
    parser.add_argument("--workdir", default="", help="Directory for generated Tcl/SPEF artifacts")
    parser.add_argument("--output", default="", help="Optional JSON output path")
    args = parser.parse_args(argv)

    if not args.run_dir and not args.crosstalk_odb and not args.crosstalk_spef:
        parser.error("Provide --run-dir and/or --crosstalk-odb / --crosstalk-spef")

    payload: dict[str, object]
    if args.run_dir:
        top, nl, sdc, corners = discover_run_corners(
            args.run_dir,
            pdk=args.pdk,
            early_derate=args.ocv_early,
            late_derate=args.ocv_late,
            max_corners=args.max_corners,
        )
        mode_names = [m.strip() for m in args.modes.split(",") if m.strip()]
        modes = build_default_modes(sdc, mode_names)
        report = run_mcmm(
            top_module=top,
            netlist_path=nl,
            corners=corners,
            modes=modes,
            strict_io_delays=args.strict_io_delays,
            workdir=args.workdir or None,
        )
        if args.crosstalk_odb or args.crosstalk_spef:
            report.crosstalk = run_crosstalk_analysis(
                odb_path=args.crosstalk_odb or None,
                rules_path=args.rcx_rules or None,
                spef_path=args.crosstalk_spef or None,
                coupling_threshold_ff=args.coupling_threshold,
                workdir=args.workdir or None,
            )
        payload = asdict(report)
    else:
        xtalk = run_crosstalk_analysis(
            odb_path=args.crosstalk_odb or None,
            rules_path=args.rcx_rules or None,
            spef_path=args.crosstalk_spef or None,
            coupling_threshold_ff=args.coupling_threshold,
            workdir=args.workdir or None,
        )
        payload = asdict(xtalk)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
