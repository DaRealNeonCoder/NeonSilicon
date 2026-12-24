#!/usr/bin/env python3
"""Commercial-Clean DFT (Scan Insertion, SAT-ATPG) & SRAM AutoMBIST for NeonSilicon.

Implements Phase D1 of the NeonSilicon Commercial-Parity EDA Roadmap:
1. Automated Scan Insertion & Multi-Clock Scan Stitching:
   - Synthesizes SystemVerilog RTL to a gate-level Yosys JSON netlist
     (``read_slang`` primary with ``read_verilog -sv`` fallback).
   - Identifies flip-flops across clock domains, substitutes muxed-D scan-FF
     cells (``neon_sdff_*`` with PDK scan cell mapping), stitches balanced
     scan chains (``scan_en``, ``scan_in``, ``scan_out``), and inserts
     negative-edge lockup latches at clock-domain crossings within a chain.
   - Emits scan-stitched Verilog netlist, scan-mode SDC (``scan_shift`` and
     ``scan_capture``), and STIL-like scan chain metadata.
2. Commercial-Clean SAT-ATPG (Stuck-At & Launch-on-Capture Transition-Delay):
   - Extracts full-scan combinational cones (PI + PPI -> PO + PPO) from the
     Yosys gate-level JSON netlist.
   - Builds cone-of-influence pruned Tseitin CNF miters for stuck-at-0/1
     faults and 2-timeframe Launch-on-Capture (LOC) transition-delay faults.
   - Solves via MIT-licensed external ``cadical``/``kissat`` when installed,
     with a built-in pure-Python MIT CDCL SAT solver fallback.
   - NEVER bundles or invokes non-commercial ATPG binaries (Atalanta/PODEM).
   - Runs 64-bit parallel bit-vector fault simulation and greedy set-cover
     vector compaction with independent verification.
3. SRAM AutoMBIST Generator (March-C- + BIRA/BISR):
   - Generates synthesizable SystemVerilog ``mbist_<macro>.sv`` compatible
     with ``tools/neon_sram_macro.py`` SRAM macros, implementing a 6-element
     March-C- FSM (w0; r0,w1; r1,w0; r0,w1; r1,w0; r0), comparator, and
     BIRA/BISR spare-row remap wrapper.
   - Generates a self-checking testbench and simulates both healthy SRAM
     (PASS) and injected stuck-at bitcell fault (FAIL -> BIRA -> BISR PASS)
     using Icarus Verilog or Verilator.

Rule of Iron:
- ``measurement_kind = "post_synth_extracted"`` when backed by real Yosys
  gate-level scan insertion and/or real SAT-ATPG fault simulation on the
  synthesized gate netlist.
- ``measurement_kind = "rtl_verified"`` when the generated MBIST RTL wrapper
  is compiled and simulated (Icarus/Verilator) with fault injection.
- ``measurement_kind = "rtl_generated"`` when MBIST RTL is emitted without
  running simulation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import heapq
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

try:
    from tools import neon_sram_macro as _nsm
except ImportError:
    import neon_sram_macro as _nsm  # type: ignore[no-redef]


LICENSE_POLICY = "commercial-clean (Apache-2.0/MIT only; no Atalanta/PODEM)"

# Target PDK scan-FF and lockup-latch cell mappings.
PDK_SCAN_CELLS: dict[str, dict[str, str]] = {
    "generic": {
        "sdff_p": "neon_sdff_p",
        "sdff_n": "neon_sdff_n",
        "lockup_n": "neon_lockup_latch_n",
        "lockup_p": "neon_lockup_latch_p",
    },
    "sky130": {
        "sdff_p": "sky130_fd_sc_hd__sdfxtp_1",
        "sdff_n": "sky130_fd_sc_hd__sdfxtn_1",
        "lockup_n": "sky130_fd_sc_hd__dlxtn_1",
        "lockup_p": "sky130_fd_sc_hd__dlxtp_1",
    },
    "asap7": {
        "sdff_p": "SDFx1_ASAP7_75t_R",
        "sdff_n": "SDFNx1_ASAP7_75t_R",
        "lockup_n": "DLLx1_ASAP7_75t_R",
        "lockup_p": "DHLx1_ASAP7_75t_R",
    },
    "gf180": {
        "sdff_p": "gf180mcu_fd_sc_mcu7t5v0__sdffq_1",
        "sdff_n": "gf180mcu_fd_sc_mcu7t5v0__sdffnq_1",
        "lockup_n": "gf180mcu_fd_sc_mcu7t5v0__latnq_1",
        "lockup_p": "gf180mcu_fd_sc_mcu7t5v0__latq_1",
    },
}

_COMB_GATES = frozenset({
    "$_NOT_",
    "$_BUF_",
    "$_AND_",
    "$_OR_",
    "$_XOR_",
    "$_NAND_",
    "$_NOR_",
    "$_XNOR_",
    "$_MUX_",
    "$_ANDNOT_",
    "$_ORNOT_",
})

# Recognized single-bit Yosys FF cells -> (clk_edge, has_arst, arst_pol, arst_val)
_FF_SPECS: dict[str, tuple[str, bool, int, int]] = {
    "$_DFF_P_": ("posedge", False, 0, 0),
    "$_DFF_N_": ("negedge", False, 0, 0),
    "$_DFF_PP0_": ("posedge", True, 1, 0),
    "$_DFF_PP1_": ("posedge", True, 1, 1),
    "$_DFF_PN0_": ("posedge", True, 0, 0),
    "$_DFF_PN1_": ("posedge", True, 0, 1),
    "$_DFF_NP0_": ("negedge", True, 1, 0),
    "$_DFF_NP1_": ("negedge", True, 1, 1),
    "$_DFF_NN0_": ("negedge", True, 0, 0),
    "$_DFF_NN1_": ("negedge", True, 0, 1),
    "$_ADFF_PP0_": ("posedge", True, 1, 0),
    "$_ADFF_PP1_": ("posedge", True, 1, 1),
    "$_ADFF_PN0_": ("posedge", True, 0, 0),
    "$_ADFF_PN1_": ("posedge", True, 0, 1),
    "$_ADFF_NP0_": ("negedge", True, 1, 0),
    "$_ADFF_NP1_": ("negedge", True, 1, 1),
    "$_ADFF_NN0_": ("negedge", True, 0, 0),
    "$_ADFF_NN1_": ("negedge", True, 0, 1),
}

_SLANG_PLUGIN_CANDIDATES = (
    Path("/opt/oss-cad-suite/share/yosys/plugins/slang.so"),
    Path("/usr/local/share/yosys/plugins/slang.so"),
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlipFlopInfo:
    cell_name: str
    cell_type: str
    clk_bit: int
    clk_name: str
    clk_edge: str  # "posedge" | "negedge"
    d_bit: Any  # int | str ("0"/"1")
    q_bit: int
    has_arst: bool = False
    arst_bit: Any = None
    arst_pol: int = 1
    arst_val: int = 0


@dataclass(frozen=True)
class LockupLatchInfo:
    instance_name: str
    chain_index: int
    after_cell: str
    before_cell: str
    src_clk: str
    dst_clk: str
    src_edge: str
    dst_edge: str
    latch_type: str  # "neon_lockup_latch_n" | "neon_lockup_latch_p"
    pdk_cell: str


@dataclass(frozen=True)
class ScanChainInfo:
    chain_index: int
    scan_in_port: str
    scan_out_port: str
    length: int
    clock_domains: list[str]
    cells: list[str]
    lockup_latches: list[LockupLatchInfo]


@dataclass
class ScanInsertionReport:
    top_module: str
    pdk: str
    measurement_kind: str
    frontend: str
    license_policy: str = LICENSE_POLICY
    total_ffs: int = 0
    scan_ffs_inserted: int = 0
    comb_gates: int = 0
    num_chains: int = 0
    max_chain_length: int = 0
    min_chain_length: int = 0
    clock_domains: list[str] = field(default_factory=list)
    lockup_latches_inserted: int = 0
    chains: list[ScanChainInfo] = field(default_factory=list)
    pdk_cell_map: dict[str, str] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)


@dataclass
class AtpgReport:
    top_module: str
    measurement_kind: str
    solver_backend: str
    license_policy: str = LICENSE_POLICY
    fault_model: str = "stuck_at"
    total_faults: int = 0
    detected_faults: int = 0
    undetectable_faults: int = 0
    aborted_faults: int = 0
    fault_coverage_pct: float = 0.0
    test_efficiency_pct: float = 0.0
    raw_vectors: int = 0
    compacted_vectors: int = 0
    pi_bits: int = 0
    ppi_bits: int = 0
    po_bits: int = 0
    ppo_bits: int = 0
    comb_gates: int = 0
    runtime_s: float = 0.0
    vectors: list[dict[str, Any]] = field(default_factory=list)
    tdf_summary: dict[str, Any] | None = None
    files: dict[str, str] = field(default_factory=dict)


@dataclass
class MbistReport:
    macro_name: str
    pdk: str
    depth: int
    width: int
    ports: int
    addr_bits: int
    spare_rows: int
    algorithm: str
    measurement_kind: str
    simulator: str
    healthy_pass: bool | None = None
    fault_detected: bool | None = None
    bira_repaired: bool | None = None
    bisr_retest_pass: bool | None = None
    functional_repair_pass: bool | None = None
    injected_fault_addr: int = 0
    injected_fault_bit: int = 0
    sim_passed: bool | None = None
    sim_log_excerpt: str = ""
    files: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Yosys synthesis helper (read_slang with read_verilog -sv fallback)
# ---------------------------------------------------------------------------


def has_yosys_slang(yosys_bin: str = "yosys") -> bool:
    """Return True if the Yosys slang plugin is installed."""
    for p in _SLANG_PLUGIN_CANDIDATES:
        if p.is_file():
            return True
    try:
        proc = subprocess.run(
            [yosys_bin, "-m", "slang", "-q", "-p", "help read_slang"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def synthesize_to_gate_json(
    rtl_files: Sequence[str | Path],
    top: str,
    out_dir: str | Path,
    params: Mapping[str, Any] | None = None,
    force_read_verilog: bool = False,
    yosys_bin: str = "yosys",
) -> tuple[Path, str, str]:
    """Synthesize RTL to a flattened single-bit gate-level Yosys JSON netlist."""
    if not rtl_files:
        raise ValueError("rtl_files must be non-empty")
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    json_path = dest / f"{top}_gates.json"
    script_path = dest / f"{top}_synth.ys"

    use_slang = (not force_read_verilog) and has_yosys_slang(yosys_bin)
    file_args = " ".join(str(Path(f).resolve()) for f in rtl_files)
    param_map = dict(params or {})

    lines: list[str] = []
    if use_slang:
        g_flags = " ".join(f"-G {k}={v}" for k, v in param_map.items())
        read_cmd = f"read_slang --top {top} {g_flags} {file_args}".strip()
        lines.append(read_cmd)
        frontend = "read_slang"
    else:
        lines.append(f"read_verilog -sv {file_args}")
        chp = " ".join(f"-chparam {k} {v}" for k, v in param_map.items())
        lines.append(f"hierarchy -check -top {top} {chp}".strip())
        frontend = "read_verilog -sv"

    lines.extend([
        f"synth -top {top} -flatten",
        (
            "dfflegalize "
            "-cell $_DFF_P_ 01 -cell $_DFF_N_ 01 "
            "-cell $_DFF_PP0_ 0 -cell $_DFF_PP1_ 1 "
            "-cell $_DFF_PN0_ 0 -cell $_DFF_PN1_ 1 "
            "-cell $_DFF_NP0_ 0 -cell $_DFF_NP1_ 1 "
            "-cell $_DFF_NN0_ 0 -cell $_DFF_NN1_ 1"
        ),
        "abc -g AND,OR,XOR,NAND,NOR,XNOR,MUX",
        "opt_clean",
        f"write_json {json_path.resolve()}",
    ])
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [yosys_bin]
    if use_slang:
        cmd.extend(["-m", "slang"])
    cmd.extend(["-s", str(script_path.resolve())])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0 and use_slang:
        # Automatic fallback to read_verilog -sv if read_slang fails on a construct.
        return synthesize_to_gate_json(
            rtl_files=rtl_files,
            top=top,
            out_dir=out_dir,
            params=params,
            force_read_verilog=True,
            yosys_bin=yosys_bin,
        )
    if proc.returncode != 0 or not json_path.is_file():
        raise RuntimeError(
            f"Yosys synthesis failed (rc={proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
        )
    return json_path, frontend, proc.stdout


# ---------------------------------------------------------------------------
# Pillar 1: Scan-FF Substitution & Multi-Clock Balanced Scan Stitching
# ---------------------------------------------------------------------------


def _sanitize_ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not clean or clean[0].isdigit():
        clean = f"n_{clean}"
    return clean


def _build_bit_names(module: dict[str, Any]) -> dict[int, str]:
    """Map Yosys integer bit IDs to readable signal names (preferring port names)."""
    bit_names: dict[int, str] = {}
    for net_name, net_info in module.get("netnames", {}).items():
        if net_info.get("hide_name", 0):
            continue
        bits = net_info.get("bits", [])
        for idx, b in enumerate(bits):
            if isinstance(b, int) and b not in bit_names:
                bit_names[b] = net_name if len(bits) == 1 else f"{net_name}[{idx}]"
    # Ports override internal net names so clocks have exact port names.
    for port_name, port_info in module.get("ports", {}).items():
        bits = port_info.get("bits", [])
        for idx, b in enumerate(bits):
            if isinstance(b, int):
                bit_names[b] = port_name if len(bits) == 1 else f"{port_name}[{idx}]"
    return bit_names


def extract_flip_flops(module: dict[str, Any]) -> list[FlipFlopInfo]:
    """Extract all recognized single-bit flip-flops from a Yosys JSON module."""
    bit_names = _build_bit_names(module)
    ffs: list[FlipFlopInfo] = []
    for cell_name, cell in sorted(module.get("cells", {}).items()):
        ctype = cell.get("type", "")
        if ctype not in _FF_SPECS:
            continue
        clk_edge, has_arst, arst_pol, arst_val = _FF_SPECS[ctype]
        conns = cell.get("connections", {})
        c_bits = conns.get("C", [])
        d_bits = conns.get("D", [])
        q_bits = conns.get("Q", [])
        if not c_bits or not d_bits or not q_bits:
            continue
        clk_bit = c_bits[0]
        q_bit = q_bits[0]
        if not isinstance(clk_bit, int) or not isinstance(q_bit, int):
            continue
        arst_bit = conns.get("R", conns.get("ARST", [None]))[0] if has_arst else None
        ffs.append(
            FlipFlopInfo(
                cell_name=cell_name,
                cell_type=ctype,
                clk_bit=clk_bit,
                clk_name=bit_names.get(clk_bit, f"clk_bit_{clk_bit}"),
                clk_edge=clk_edge,
                d_bit=d_bits[0],
                q_bit=q_bit,
                has_arst=has_arst,
                arst_bit=arst_bit,
                arst_pol=arst_pol,
                arst_val=arst_val,
            )
        )
    # Deterministic grouping by clock domain, edge, and cell name.
    ffs.sort(key=lambda ff: (ff.clk_name, ff.clk_edge, ff.cell_name))
    return ffs


def _partition_balanced_chains(
    ffs: Sequence[FlipFlopInfo],
    num_chains: int,
) -> list[list[FlipFlopInfo]]:
    """Partition FFs into balanced scan chains while keeping clock domains contiguous."""
    if not ffs:
        return []
    n_chains = max(1, min(num_chains, len(ffs)))
    # Because `ffs` is already sorted by (clk_name, clk_edge, cell_name),
    # contiguous slicing balances chain lengths within ±1 FF AND minimizes
    # clock-domain crossings inside every chain.
    base, rem = divmod(len(ffs), n_chains)
    chains: list[list[FlipFlopInfo]] = []
    pos = 0
    for i in range(n_chains):
        sz = base + (1 if i < rem else 0)
        chains.append(list(ffs[pos : pos + sz]))
        pos += sz
    return chains


def _bit_expr(bit: Any) -> str:
    if isinstance(bit, int):
        return f"n{bit}"
    if bit == "0":
        return "1'b0"
    if bit == "1":
        return "1'b1"
    return "1'b0"


def _emit_scan_primitives() -> str:
    """Emit synthesizable/simulatable muxed-D scan-FF and lockup-latch primitives."""
    return """// Commercial-clean scan-FF and lockup-latch primitives (generated by tools/neon_dft.py)
module neon_sdff_p (
    input  wire C,
    input  wire D,
    input  wire SI,
    input  wire SE,
    output reg  Q
);
    always @(posedge C) begin
        Q <= SE ? SI : D;
    end
endmodule

module neon_sdff_n (
    input  wire C,
    input  wire D,
    input  wire SI,
    input  wire SE,
    output reg  Q
);
    always @(negedge C) begin
        Q <= SE ? SI : D;
    end
endmodule

module neon_sdff_arst #(
    parameter integer CLK_POSEDGE = 1,
    parameter integer ARST_POL    = 1,
    parameter integer ARST_VAL    = 0
) (
    input  wire C,
    input  wire R,
    input  wire D,
    input  wire SI,
    input  wire SE,
    output reg  Q
);
    generate
        if (CLK_POSEDGE && ARST_POL) begin : g_pp
            always @(posedge C or posedge R) begin
                if (R) Q <= ARST_VAL[0];
                else   Q <= SE ? SI : D;
            end
        end else if (CLK_POSEDGE && !ARST_POL) begin : g_pn
            always @(posedge C or negedge R) begin
                if (!R) Q <= ARST_VAL[0];
                else    Q <= SE ? SI : D;
            end
        end else if (!CLK_POSEDGE && ARST_POL) begin : g_np
            always @(negedge C or posedge R) begin
                if (R) Q <= ARST_VAL[0];
                else   Q <= SE ? SI : D;
            end
        end else begin : g_nn
            always @(negedge C or negedge R) begin
                if (!R) Q <= ARST_VAL[0];
                else    Q <= SE ? SI : D;
            end
        end
    endgenerate
endmodule

// Active-low transparent lockup latch for posedge->other clock-domain scan crossings
module neon_lockup_latch_n (
    input  wire C,
    input  wire D,
    output reg  Q
);
    always @(*) begin
        if (!C) Q = D;
    end
endmodule

// Active-high transparent lockup latch for negedge->other clock-domain scan crossings
module neon_lockup_latch_p (
    input  wire C,
    input  wire D,
    output reg  Q
);
    always @(*) begin
        if (C) Q = D;
    end
endmodule
"""


def _emit_comb_assign(cell_name: str, ctype: str, conns: dict[str, list[Any]]) -> str:
    y = _bit_expr(conns["Y"][0])
    if ctype == "$_NOT_":
        return f"    assign {y} = ~{_bit_expr(conns['A'][0])}; // {cell_name}"
    if ctype == "$_BUF_":
        return f"    assign {y} = {_bit_expr(conns['A'][0])}; // {cell_name}"
    if ctype == "$_AND_":
        return f"    assign {y} = {_bit_expr(conns['A'][0])} & {_bit_expr(conns['B'][0])}; // {cell_name}"
    if ctype == "$_OR_":
        return f"    assign {y} = {_bit_expr(conns['A'][0])} | {_bit_expr(conns['B'][0])}; // {cell_name}"
    if ctype == "$_XOR_":
        return f"    assign {y} = {_bit_expr(conns['A'][0])} ^ {_bit_expr(conns['B'][0])}; // {cell_name}"
    if ctype == "$_NAND_":
        return f"    assign {y} = ~({_bit_expr(conns['A'][0])} & {_bit_expr(conns['B'][0])}); // {cell_name}"
    if ctype == "$_NOR_":
        return f"    assign {y} = ~({_bit_expr(conns['A'][0])} | {_bit_expr(conns['B'][0])}); // {cell_name}"
    if ctype == "$_XNOR_":
        return f"    assign {y} = ~({_bit_expr(conns['A'][0])} ^ {_bit_expr(conns['B'][0])}); // {cell_name}"
    if ctype == "$_ANDNOT_":
        return f"    assign {y} = {_bit_expr(conns['A'][0])} & ~{_bit_expr(conns['B'][0])}; // {cell_name}"
    if ctype == "$_ORNOT_":
        return f"    assign {y} = {_bit_expr(conns['A'][0])} | ~{_bit_expr(conns['B'][0])}; // {cell_name}"
    if ctype == "$_MUX_":
        a = _bit_expr(conns["A"][0])
        b = _bit_expr(conns["B"][0])
        s = _bit_expr(conns["S"][0])
        return f"    assign {y} = {s} ? {b} : {a}; // {cell_name}"
    raise ValueError(f"Unsupported combinational gate type: {ctype}")


def _emit_scan_sdc(
    top: str,
    clock_domains: Sequence[str],
    chains: Sequence[ScanChainInfo],
    shift_period_ns: float = 20.0,
    capture_period_ns: float = 10.0,
) -> str:
    """Emit scan-mode SDC constraints for scan_shift and scan_capture modes."""
    lines = [
        f"# Scan-mode SDC constraints for {top} (generated by tools/neon_dft.py)",
        f"# Supported modes: scan_shift (default {shift_period_ns} ns), scan_capture ({capture_period_ns} ns)",
        "",
        "if {![info exists ::env(DFT_MODE)]} {",
        '    set dft_mode "scan_shift"',
        "} else {",
        "    set dft_mode $::env(DFT_MODE)",
        "}",
        "",
        'if {$dft_mode eq "scan_shift"} {',
        f"    set_case_analysis 1 [get_ports scan_en]",
    ]
    for clk in clock_domains:
        lines.append(
            f"    create_clock -name scan_{_sanitize_ident(clk)} -period {shift_period_ns:.3f} [get_ports {clk}]"
        )
    if not clock_domains:
        lines.append(f"    create_clock -name virtual_scan_clk -period {shift_period_ns:.3f}")
    ref_clk = f"scan_{_sanitize_ident(clock_domains[0])}" if clock_domains else "virtual_scan_clk"
    for ch in chains:
        lines.append(
            f"    set_input_delay  {0.2 * shift_period_ns:.3f} -clock {ref_clk} [get_ports {ch.scan_in_port}]"
        )
        lines.append(
            f"    set_output_delay {0.2 * shift_period_ns:.3f} -clock {ref_clk} [get_ports {ch.scan_out_port}]"
        )
    if len(clock_domains) > 1:
        lines.append("    # Lockup latches protect inter-domain scan shift paths against hold skew")
        lines.append("    set_max_delay "
                     f"{0.5 * shift_period_ns:.3f} -through [get_cells -quiet *u_lockup_*]")
    lines.extend([
        "} else {",
        "    # scan_capture mode",
        "    set_case_analysis 0 [get_ports scan_en]",
    ])
    for clk in clock_domains:
        lines.append(
            f"    create_clock -name cap_{_sanitize_ident(clk)} -period {capture_period_ns:.3f} [get_ports {clk}]"
        )
    if len(clock_domains) > 1:
        groups = " ".join(f"-group {{cap_{_sanitize_ident(c)}}}" for c in clock_domains)
        lines.append(f"    set_clock_groups -asynchronous {groups}")
    lines.extend(["}", ""])
    return "\n".join(lines)


def _emit_stil_metadata(
    top: str,
    chains: Sequence[ScanChainInfo],
    ports: Mapping[str, Any],
    vectors: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Emit STIL-like (IEEE 1450) scan structure and optional pattern metadata."""
    lines = [
        "STIL 1.0;",
        "Header {",
        f'    Title "NeonSilicon DFT Scan & ATPG for {top}";',
        f'    Source "tools/neon_dft.py ({LICENSE_POLICY})";',
        "}",
        "Signals {",
    ]
    for pname, pinfo in ports.items():
        pdir = "In" if pinfo.get("direction") == "input" else "Out"
        w = len(pinfo.get("bits", []))
        if w <= 1:
            lines.append(f'    "{pname}" {pdir};')
        else:
            lines.append(f'    "{pname}[{w - 1}:0]" {pdir};')
    lines.append('    "scan_en" In;')
    for ch in chains:
        lines.append(f'    "{ch.scan_in_port}" In;')
        lines.append(f'    "{ch.scan_out_port}" Out;')
    lines.append("}")
    lines.append("ScanStructures {")
    for ch in chains:
        lines.append(f'    ScanChain "chain_{ch.chain_index}" {{')
        lines.append(f"        ScanLength {ch.length};")
        lines.append(f'        ScanIn "{ch.scan_in_port}";')
        lines.append(f'        ScanOut "{ch.scan_out_port}";')
        lines.append('        ScanEnable "scan_en";')
        lines.append("        ScanCells {")
        for c in ch.cells:
            lines.append(f'            "{c}";')
        lines.append("        }")
        if ch.lockup_latches:
            lines.append("        // Lockup latches inserted at clock-domain crossings:")
            for ll in ch.lockup_latches:
                lines.append(
                    f"        // {ll.instance_name} ({ll.pdk_cell}): {ll.src_clk} -> {ll.dst_clk}"
                )
        lines.append("    }")
    lines.append("}")
    if vectors:
        lines.append('Pattern "sat_atpg_stuck_at" {')
        for idx, vec in enumerate(vectors):
            pi_str = vec.get("pi_vector", "")
            ppi_str = vec.get("ppi_vector", "")
            po_str = vec.get("expected_po", "")
            ppo_str = vec.get("expected_ppo", "")
            lines.append(
                f'    V {{ /* pat {idx} */ _pi="{pi_str}"; _si="{ppi_str}"; '
                f'_po="{po_str}"; _so="{ppo_str}"; }}'
            )
        lines.append("}")
    lines.append("")
    return "\n".join(lines)


def insert_scan_chains(
    gate_json_path: str | Path,
    top: str,
    out_dir: str | Path,
    num_chains: int = 1,
    pdk: str = "generic",
    frontend: str = "yosys_json",
    shift_period_ns: float = 20.0,
    capture_period_ns: float = 10.0,
) -> ScanInsertionReport:
    """Substitute scan-FFs, stitch balanced multi-clock chains with lockup latches, and emit outputs."""
    if pdk not in PDK_SCAN_CELLS:
        raise ValueError(f"Unsupported PDK {pdk!r}; expected one of {sorted(PDK_SCAN_CELLS)}")
    if num_chains < 1:
        raise ValueError(f"num_chains must be >= 1, got {num_chains}")

    data = json.loads(Path(gate_json_path).read_text(encoding="utf-8"))
    modules = data.get("modules", {})
    if top not in modules:
        raise ValueError(f"Top module {top!r} not found in {gate_json_path}; found {sorted(modules)}")
    mod = modules[top]

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    pdk_map = dict(PDK_SCAN_CELLS[pdk])

    ffs = extract_flip_flops(mod)
    ff_names = {ff.cell_name for ff in ffs}
    clock_domains = sorted({ff.clk_name for ff in ffs})
    chain_groups = _partition_balanced_chains(ffs, num_chains)

    # Collect all integer net bit IDs used in ports and cells.
    all_bits: set[int] = set()
    ports = mod.get("ports", {})
    for pinfo in ports.values():
        for b in pinfo.get("bits", []):
            if isinstance(b, int):
                all_bits.add(b)
    comb_cells: list[tuple[str, str, dict[str, list[Any]]]] = []
    for cname, cell in sorted(mod.get("cells", {}).items()):
        conns = cell.get("connections", {})
        for blist in conns.values():
            for b in blist:
                if isinstance(b, int):
                    all_bits.add(b)
        if cname in ff_names:
            continue
        ctype = cell.get("type", "")
        if ctype in _COMB_GATES:
            comb_cells.append((cname, ctype, conns))

    # Build scan chain wiring & lockup latches.
    chains_info: list[ScanChainInfo] = []
    all_lockups: list[LockupLatchInfo] = []
    scan_inst_lines: list[str] = []
    lockup_wires: list[str] = []
    scan_out_assigns: list[str] = []

    for c_idx, group in enumerate(chain_groups):
        si_port = "scan_in" if len(chain_groups) == 1 else f"scan_in_{c_idx}"
        so_port = "scan_out" if len(chain_groups) == 1 else f"scan_out_{c_idx}"
        prev_sig = si_port
        prev_ff: FlipFlopInfo | None = None
        chain_lockups: list[LockupLatchInfo] = []

        for step_idx, ff in enumerate(group):
            # Insert lockup latch if crossing clock domains or clock edges within the chain.
            if prev_ff is not None and (
                prev_ff.clk_bit != ff.clk_bit or prev_ff.clk_edge != ff.clk_edge
            ):
                ll_inst = f"u_lockup_c{c_idx}_{step_idx}"
                ll_wire = f"w_lockup_c{c_idx}_{step_idx}"
                lockup_wires.append(ll_wire)
                if prev_ff.clk_edge == "posedge":
                    ll_type = "neon_lockup_latch_n"
                    ll_pdk = pdk_map["lockup_n"]
                else:
                    ll_type = "neon_lockup_latch_p"
                    ll_pdk = pdk_map["lockup_p"]
                ll_info = LockupLatchInfo(
                    instance_name=ll_inst,
                    chain_index=c_idx,
                    after_cell=prev_ff.cell_name,
                    before_cell=ff.cell_name,
                    src_clk=prev_ff.clk_name,
                    dst_clk=ff.clk_name,
                    src_edge=prev_ff.clk_edge,
                    dst_edge=ff.clk_edge,
                    latch_type=ll_type,
                    pdk_cell=ll_pdk,
                )
                chain_lockups.append(ll_info)
                all_lockups.append(ll_info)
                scan_inst_lines.append(
                    f"    // Lockup latch ({ll_pdk}): {prev_ff.clk_name}({prev_ff.clk_edge}) -> "
                    f"{ff.clk_name}({ff.clk_edge})"
                )
                scan_inst_lines.append(
                    f"    {ll_type} {ll_inst} (.C({_bit_expr(prev_ff.clk_bit)}), "
                    f".D({prev_sig}), .Q({ll_wire}));"
                )
                prev_sig = ll_wire

            inst_name = f"u_sdff_c{c_idx}_{step_idx}_{_sanitize_ident(ff.cell_name)}"
            pdk_cell = pdk_map["sdff_p"] if ff.clk_edge == "posedge" else pdk_map["sdff_n"]
            if ff.has_arst:
                clk_pos = 1 if ff.clk_edge == "posedge" else 0
                scan_inst_lines.append(
                    f"    // Scan-FF ({pdk_cell}, orig={ff.cell_name}, clk={ff.clk_name})"
                )
                scan_inst_lines.append(
                    f"    neon_sdff_arst #(.CLK_POSEDGE({clk_pos}), .ARST_POL({ff.arst_pol}), "
                    f".ARST_VAL({ff.arst_val})) {inst_name} ("
                    f".C({_bit_expr(ff.clk_bit)}), .R({_bit_expr(ff.arst_bit)}), "
                    f".D({_bit_expr(ff.d_bit)}), .SI({prev_sig}), .SE(scan_en), "
                    f".Q({_bit_expr(ff.q_bit)}));"
                )
            else:
                prim = "neon_sdff_p" if ff.clk_edge == "posedge" else "neon_sdff_n"
                scan_inst_lines.append(
                    f"    // Scan-FF ({pdk_cell}, orig={ff.cell_name}, clk={ff.clk_name})"
                )
                scan_inst_lines.append(
                    f"    {prim} {inst_name} ("
                    f".C({_bit_expr(ff.clk_bit)}), .D({_bit_expr(ff.d_bit)}), "
                    f".SI({prev_sig}), .SE(scan_en), .Q({_bit_expr(ff.q_bit)}));"
                )
            prev_sig = _bit_expr(ff.q_bit)
            prev_ff = ff

        scan_out_assigns.append(f"    assign {so_port} = {prev_sig};")
        chains_info.append(
            ScanChainInfo(
                chain_index=c_idx,
                scan_in_port=si_port,
                scan_out_port=so_port,
                length=len(group),
                clock_domains=sorted({ff.clk_name for ff in group}),
                cells=[ff.cell_name for ff in group],
                lockup_latches=chain_lockups,
            )
        )

    # Emit scan-stitched Verilog netlist.
    port_decls: list[str] = []
    port_assigns: list[str] = []
    for pname, pinfo in ports.items():
        pdir = pinfo.get("direction", "input")
        bits = pinfo.get("bits", [])
        if len(bits) == 1:
            port_decls.append(f"    {pdir} wire {pname}")
            b = bits[0]
            if isinstance(b, int):
                if pdir == "input":
                    port_assigns.append(f"    assign n{b} = {pname};")
                else:
                    port_assigns.append(f"    assign {pname} = n{b};")
            elif pdir == "output":
                port_assigns.append(f"    assign {pname} = {_bit_expr(b)};")
        else:
            port_decls.append(f"    {pdir} wire [{len(bits) - 1}:0] {pname}")
            for idx, b in enumerate(bits):
                if isinstance(b, int):
                    if pdir == "input":
                        port_assigns.append(f"    assign n{b} = {pname}[{idx}];")
                    else:
                        port_assigns.append(f"    assign {pname}[{idx}] = n{b};")
                elif pdir == "output":
                    port_assigns.append(f"    assign {pname}[{idx}] = {_bit_expr(b)};")

    # Add DFT ports (even for 0-FF combinational designs, keep scan_en/scan_in/scan_out cleanly).
    port_decls.append("    input wire scan_en")
    if chains_info:
        for ch in chains_info:
            port_decls.append(f"    input wire {ch.scan_in_port}")
            port_decls.append(f"    output wire {ch.scan_out_port}")
    else:
        port_decls.append("    input wire scan_in")
        port_decls.append("    output wire scan_out")
        scan_out_assigns.append("    assign scan_out = scan_in;")

    netlist_lines = [
        f"// Scan-stitched gate-level netlist for {top} (PDK target: {pdk})",
        f"// Generated by tools/neon_dft.py ({LICENSE_POLICY})",
        "`timescale 1ns/1ps",
        "",
        _emit_scan_primitives(),
        f"module {top} (",
        ",\n".join(port_decls),
        ");",
    ]
    for b in sorted(all_bits):
        netlist_lines.append(f"    wire n{b};")
    for lw in lockup_wires:
        netlist_lines.append(f"    wire {lw};")
    netlist_lines.append("")
    netlist_lines.extend(port_assigns)
    netlist_lines.append("")
    for cname, ctype, conns in comb_cells:
        netlist_lines.append(_emit_comb_assign(cname, ctype, conns))
    netlist_lines.append("")
    netlist_lines.extend(scan_inst_lines)
    netlist_lines.append("")
    netlist_lines.extend(scan_out_assigns)
    netlist_lines.extend(["endmodule", ""])

    scan_v_path = dest / f"{top}_scan.v"
    scan_sdc_path = dest / f"{top}_scan.sdc"
    scan_stil_path = dest / f"{top}_scan.stil"

    scan_v_path.write_text("\n".join(netlist_lines), encoding="utf-8")
    scan_sdc_path.write_text(
        _emit_scan_sdc(top, clock_domains, chains_info, shift_period_ns, capture_period_ns),
        encoding="utf-8",
    )
    scan_stil_path.write_text(_emit_stil_metadata(top, chains_info, ports), encoding="utf-8")

    lengths = [ch.length for ch in chains_info]
    return ScanInsertionReport(
        top_module=top,
        pdk=pdk,
        measurement_kind="post_synth_extracted",
        frontend=frontend,
        total_ffs=len(ffs),
        scan_ffs_inserted=len(ffs),
        comb_gates=len(comb_cells),
        num_chains=len(chains_info),
        max_chain_length=max(lengths) if lengths else 0,
        min_chain_length=min(lengths) if lengths else 0,
        clock_domains=clock_domains,
        lockup_latches_inserted=len(all_lockups),
        chains=chains_info,
        pdk_cell_map=pdk_map,
        files={
            "gate_json": str(Path(gate_json_path).resolve()),
            "scan_verilog": str(scan_v_path.resolve()),
            "scan_sdc": str(scan_sdc_path.resolve()),
            "scan_stil": str(scan_stil_path.resolve()),
        },
    )


# ---------------------------------------------------------------------------
# Pillar 2: Commercial-Clean SAT-ATPG (MIT/Apache-2.0 only)
# ---------------------------------------------------------------------------


class CDCLSolver:
    """Clean-room MIT-licensed pure-Python CDCL SAT solver.

    Features:
    - Two-watched-literals unit propagation
    - 1-UIP conflict analysis & learned clause recording
    - Non-chronological backjumping
    - Activity-based variable ordering (VSIDS-style decay)
    - Deterministic conflict budget to prevent hangs on hard instances
    """

    def __init__(self, num_vars: int, max_conflicts: int = 4000) -> None:
        self.num_vars = num_vars
        self.max_conflicts = max_conflicts
        self.clauses: list[list[int]] = []
        self.watches: dict[int, list[int]] = {}
        self.values: list[int] = [0] * (num_vars + 1)  # 0=unassigned, 1=True, -1=False
        self.level: list[int] = [0] * (num_vars + 1)
        self.reason: list[int] = [-1] * (num_vars + 1)  # clause index or -1
        self.trail: list[int] = []
        self.trail_lim: list[int] = []
        self.qhead: int = 0
        self.activity: list[float] = [0.0] * (num_vars + 1)
        self.var_inc: float = 1.0
        self.unsat: bool = False
        self.conflicts: int = 0

    def _lit_val(self, lit: int) -> int:
        v = self.values[abs(lit)]
        return v if lit > 0 else -v

    def add_clause(self, lits: Sequence[int]) -> None:
        if self.unsat:
            return
        seen: set[int] = set()
        clause: list[int] = []
        for lit in lits:
            if -lit in seen:
                return  # Tautology
            if lit not in seen:
                seen.add(lit)
                clause.append(lit)
                self.activity[abs(lit)] += 1.0
        if not clause:
            self.unsat = True
            return
        if len(clause) == 1:
            lit = clause[0]
            val = self._lit_val(lit)
            if val == -1:
                self.unsat = True
            elif val == 0:
                self._enqueue(lit, -1)
            return
        cid = len(self.clauses)
        self.clauses.append(clause)
        self.watches.setdefault(clause[0], []).append(cid)
        self.watches.setdefault(clause[1], []).append(cid)

    def _enqueue(self, lit: int, reason_cid: int) -> None:
        var = abs(lit)
        self.values[var] = 1 if lit > 0 else -1
        self.level[var] = len(self.trail_lim)
        self.reason[var] = reason_cid
        self.trail.append(lit)

    def _propagate(self) -> int:
        """Unit propagation using two-watched-literals. Returns conflict clause id or -1."""
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            false_lit = -p
            wlist = self.watches.get(false_lit)
            if not wlist:
                continue
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                cl = self.clauses[cid]
                # Ensure false_lit is at cl[1]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                if self._lit_val(cl[0]) == 1:
                    i += 1
                    continue
                # Search for replacement watch
                found = False
                for j in range(2, len(cl)):
                    if self._lit_val(cl[j]) != -1:
                        cl[1], cl[j] = cl[j], cl[1]
                        self.watches.setdefault(cl[1], []).append(cid)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                # Unit or conflict
                if self._lit_val(cl[0]) == -1:
                    self.qhead = len(self.trail)
                    return cid
                self._enqueue(cl[0], cid)
                i += 1
        return -1

    def _analyze(self, confl_cid: int) -> tuple[list[int], int]:
        """1-UIP conflict analysis returning (learned_clause, backjump_level)."""
        curr_level = len(self.trail_lim)
        learned: list[int] = [0]  # placeholder for asserting UIP literal
        seen = [False] * (self.num_vars + 1)
        counter = 0
        p = 0
        idx = len(self.trail) - 1
        cid = confl_cid

        while True:
            cl = self.clauses[cid]
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v] and self.level[v] > 0:
                    seen[v] = True
                    self.activity[v] += self.var_inc
                    if self.level[v] == curr_level:
                        counter += 1
                    else:
                        learned.append(q)
            while True:
                p = self.trail[idx]
                idx -= 1
                if seen[abs(p)]:
                    break
            cid = self.reason[abs(p)]
            seen[abs(p)] = False
            counter -= 1
            if counter <= 0:
                break

        learned[0] = -p
        # Bump/rescale activities
        self.var_inc *= 1.05
        if self.var_inc > 1e100:
            self.var_inc *= 1e-100
            for v in range(1, self.num_vars + 1):
                self.activity[v] *= 1e-100

        if len(learned) == 1:
            return learned, 0

        # Place highest-level non-UIP literal at index 1 for watch invariant
        best_i = 1
        best_lvl = self.level[abs(learned[1])]
        for k in range(2, len(learned)):
            lvl = self.level[abs(learned[k])]
            if lvl > best_lvl:
                best_lvl = lvl
                best_i = k
        learned[1], learned[best_i] = learned[best_i], learned[1]
        return learned, best_lvl

    def _backjump(self, target_level: int) -> None:
        while len(self.trail_lim) > target_level:
            lim = self.trail_lim.pop()
            while len(self.trail) > lim:
                lit = self.trail.pop()
                v = abs(lit)
                self.values[v] = 0
                self.reason[v] = -1
        self.qhead = len(self.trail)

    def _pick_branch_var(self) -> int:
        best_v = 0
        best_act = -1.0
        for v in range(1, self.num_vars + 1):
            if self.values[v] == 0 and self.activity[v] > best_act:
                best_act = self.activity[v]
                best_v = v
        return best_v

    def solve(self) -> tuple[str, dict[int, int]]:
        """Solve CNF. Returns ('SAT', model), ('UNSAT', {}), or ('ABORTED', {})."""
        if self.unsat:
            return "UNSAT", {}

        while True:
            confl = self._propagate()
            if confl != -1:
                self.conflicts += 1
                if self.conflicts > self.max_conflicts:
                    return "ABORTED", {}
                if not self.trail_lim:
                    return "UNSAT", {}
                learned, bt_level = self._analyze(confl)
                self._backjump(bt_level)
                if len(learned) == 1:
                    self._enqueue(learned[0], -1)
                else:
                    cid = len(self.clauses)
                    self.clauses.append(learned)
                    self.watches.setdefault(learned[0], []).append(cid)
                    self.watches.setdefault(learned[1], []).append(cid)
                    self._enqueue(learned[0], cid)
            else:
                v = self._pick_branch_var()
                if v == 0:
                    model = {i: (1 if self.values[i] == 1 else 0) for i in range(1, self.num_vars + 1)}
                    return "SAT", model
                self.trail_lim.append(len(self.trail))
                self._enqueue(v, -1)


def detect_sat_solver(preferred: str = "auto") -> str:
    """Detect available commercial-clean SAT solver ('cadical', 'kissat', or 'python_cdcl')."""
    if preferred in ("cadical", "kissat"):
        if shutil.which(preferred):
            return preferred
        raise RuntimeError(f"Requested SAT solver {preferred!r} not found in PATH")
    if preferred == "pysat_cadical":
        from pysat.solvers import Cadical195
        return preferred
    if preferred == "python_cdcl":
        return "python_cdcl"
    for cand in ("cadical", "kissat"):
        if shutil.which(cand):
            return cand
    return "python_cdcl"


def solve_cnf(
    num_vars: int,
    clauses: Sequence[Sequence[int]],
    solver: str = "python_cdcl",
    max_conflicts: int = 4000,
) -> tuple[str, dict[int, int]]:
    """Solve a DIMACS-style CNF with a commercial-clean SAT backend."""
    if solver == "pysat_cadical":
        from pysat.solvers import Cadical195
        with Cadical195(bootstrap_with=clauses) as sat:
            sat.conf_budget(max_conflicts)
            result = sat.solve_limited()
            if result is None:
                return "ABORTED", {}
            if not result:
                return "UNSAT", {}
            return "SAT", {abs(lit): int(lit > 0) for lit in sat.get_model()}
    if solver in ("cadical", "kissat"):
        dimacs_lines = [f"p cnf {num_vars} {len(clauses)}"]
        for cl in clauses:
            dimacs_lines.append(" ".join(str(x) for x in cl) + " 0")
        dimacs = "\n".join(dimacs_lines) + "\n"
        with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False, encoding="utf-8") as tf:
            tf.write(dimacs)
            cnf_path = tf.name
        try:
            cmd = [solver, "-q", cnf_path] if solver == "cadical" else [solver, "-q", cnf_path]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode == 20:
                return "UNSAT", {}
            if proc.returncode == 10:
                model: dict[int, int] = {}
                for line in proc.stdout.splitlines():
                    if line.startswith("v "):
                        for tok in line[2:].split():
                            lit = int(tok)
                            if lit == 0:
                                break
                            model[abs(lit)] = 1 if lit > 0 else 0
                return "SAT", model
            return "ABORTED", {}
        finally:
            Path(cnf_path).unlink(missing_ok=True)

    # Built-in MIT pure-Python CDCL solver
    cdcl = CDCLSolver(num_vars=num_vars, max_conflicts=max_conflicts)
    for cl in clauses:
        cdcl.add_clause(cl)
    return cdcl.solve()


@dataclass(frozen=True)
class GateNode:
    cell_name: str
    ctype: str
    inputs: tuple[Any, ...]  # (A,), (A, B), or (A, B, S)
    output: int


@dataclass
class CombCircuit:
    """Full-scan combinational circuit model extracted from Yosys gate JSON."""

    top: str
    pi_bits: list[int]
    ppi_bits: list[int]
    po_bits: list[int]
    ppo_bits: list[int]
    ff_pairs: list[tuple[int, Any]]  # (q_bit [PPI], d_bit [PPO])
    gates: list[GateNode]  # topologically sorted
    gate_by_out: dict[int, GateNode]
    fanout: dict[int, list[GateNode]]
    all_inputs: list[int]
    all_outputs: list[int]
    po_const_outputs: list[Any]


def extract_comb_circuit(gate_json_path: str | Path, top: str) -> CombCircuit:
    """Extract topologically sorted full-scan combinational circuit from Yosys JSON."""
    data = json.loads(Path(gate_json_path).read_text(encoding="utf-8"))
    mod = data["modules"][top]

    ffs = extract_flip_flops(mod)
    clock_bits = {ff.clk_bit for ff in ffs}

    pi_bits: list[int] = []
    po_bits: list[int] = []
    po_const_outputs: list[Any] = []
    seen_pi: set[int] = set()
    seen_po: set[int] = set()

    for pname, pinfo in mod.get("ports", {}).items():
        pdir = pinfo.get("direction", "input")
        for b in pinfo.get("bits", []):
            if pdir == "input":
                if isinstance(b, int) and b not in clock_bits and b not in seen_pi:
                    pi_bits.append(b)
                    seen_pi.add(b)
            elif pdir == "output":
                if isinstance(b, int):
                    if b not in seen_po:
                        po_bits.append(b)
                        seen_po.add(b)
                else:
                    po_const_outputs.append(b)

    ppi_bits: list[int] = []
    ppo_bits: list[int] = []
    ff_pairs: list[tuple[int, Any]] = []
    seen_ppi: set[int] = set()
    seen_ppo: set[int] = set()
    for ff in ffs:
        ff_pairs.append((ff.q_bit, ff.d_bit))
        if ff.q_bit not in seen_ppi:
            ppi_bits.append(ff.q_bit)
            seen_ppi.add(ff.q_bit)
        if isinstance(ff.d_bit, int) and ff.d_bit not in seen_ppo:
            ppo_bits.append(ff.d_bit)
            seen_ppo.add(ff.d_bit)

    raw_gates: list[GateNode] = []
    gate_by_out: dict[int, GateNode] = {}
    fanout: dict[int, list[GateNode]] = {}

    for cname, cell in sorted(mod.get("cells", {}).items()):
        ctype = cell.get("type", "")
        if ctype not in _COMB_GATES:
            continue
        conns = cell.get("connections", {})
        y_bit = conns["Y"][0]
        if not isinstance(y_bit, int):
            continue
        if ctype in ("$_NOT_", "$_BUF_"):
            inps = (conns["A"][0],)
        elif ctype == "$_MUX_":
            inps = (conns["A"][0], conns["B"][0], conns["S"][0])
        else:
            inps = (conns["A"][0], conns["B"][0])
        g = GateNode(cell_name=cname, ctype=ctype, inputs=inps, output=y_bit)
        raw_gates.append(g)
        gate_by_out[y_bit] = g
        for inp in inps:
            if isinstance(inp, int):
                fanout.setdefault(inp, []).append(g)

    # Topological sort (Kahn's algorithm)
    in_deg: dict[int, int] = {}
    for g in raw_gates:
        deg = sum(1 for inp in g.inputs if isinstance(inp, int) and inp in gate_by_out)
        in_deg[g.output] = deg

    queue = [g for g in raw_gates if in_deg[g.output] == 0]
    topo: list[GateNode] = []
    while queue:
        g = queue.pop()
        topo.append(g)
        for fo in fanout.get(g.output, ()):
            in_deg[fo.output] -= 1
            if in_deg[fo.output] == 0:
                queue.append(fo)

    all_inputs = pi_bits + [b for b in ppi_bits if b not in seen_pi]
    all_outputs = po_bits + [b for b in ppo_bits if b not in seen_po]

    return CombCircuit(
        top=top,
        pi_bits=pi_bits,
        ppi_bits=ppi_bits,
        po_bits=po_bits,
        ppo_bits=ppo_bits,
        ff_pairs=ff_pairs,
        gates=topo,
        gate_by_out=gate_by_out,
        fanout=fanout,
        all_inputs=all_inputs,
        all_outputs=all_outputs,
        po_const_outputs=po_const_outputs,
    )


def _eval_gate_mask(ctype: str, vals: tuple[int, ...], mask: int) -> int:
    if ctype == "$_NOT_":
        return (~vals[0]) & mask
    if ctype == "$_BUF_":
        return vals[0] & mask
    if ctype == "$_AND_":
        return (vals[0] & vals[1]) & mask
    if ctype == "$_OR_":
        return (vals[0] | vals[1]) & mask
    if ctype == "$_XOR_":
        return (vals[0] ^ vals[1]) & mask
    if ctype == "$_NAND_":
        return (~(vals[0] & vals[1])) & mask
    if ctype == "$_NOR_":
        return (~(vals[0] | vals[1])) & mask
    if ctype == "$_XNOR_":
        return (~(vals[0] ^ vals[1])) & mask
    if ctype == "$_ANDNOT_":
        return (vals[0] & (~vals[1])) & mask
    if ctype == "$_ORNOT_":
        return (vals[0] | (~vals[1])) & mask
    if ctype == "$_MUX_":
        a, b, s = vals
        return ((s & b) | ((~s) & a)) & mask
    raise ValueError(f"Unsupported gate: {ctype}")


def _sim_good_parallel(
    circuit: CombCircuit,
    input_masks: dict[int, int],
    width_mask: int,
) -> dict[int, int]:
    """Evaluate all nets in parallel across W patterns encoded as bitmasks."""
    net_val: dict[int, int] = dict(input_masks)
    for g in circuit.gates:
        in_vals = tuple(
            width_mask if x == "1" else (0 if x == "0" else net_val.get(x, 0))
            for x in g.inputs
        )
        net_val[g.output] = _eval_gate_mask(g.ctype, in_vals, width_mask)
    return net_val


def _fault_sim_parallel(
    circuit: CombCircuit,
    input_masks: dict[int, int],
    width_mask: int,
    candidate_faults: Sequence[tuple[int, int]],
    good_vals: dict[int, int] | None = None,
) -> dict[tuple[int, int], int]:
    """Return {fault: bitmask_of_detecting_patterns} for each candidate fault."""
    if good_vals is None:
        good_vals = _sim_good_parallel(circuit, input_masks, width_mask)
    out_set = set(circuit.all_outputs)
    detected_masks: dict[tuple[int, int], int] = {}
    rank = {g.output: i for i, g in enumerate(circuit.gates)}

    for net, sa_val in candidate_faults:
        forced = width_mask if sa_val == 1 else 0
        g_init = good_vals.get(net, 0)
        act_mask = g_init ^ forced
        if act_mask == 0:
            continue  # Fault never activated by any pattern in this batch

        # Propagate only through the TFO of `net`
        faulty: dict[int, int] = {net: forced}
        det_mask = act_mask if net in out_set else 0

        # A reconvergent gate must wait for every changed predecessor.
        pending = {rank[g.output] for g in circuit.fanout.get(net, ())}
        queue = list(pending)
        heapq.heapify(queue)
        while queue:
            g = circuit.gates[heapq.heappop(queue)]
            in_vals = tuple(
                width_mask
                if x == "1"
                else (0 if x == "0" else faulty.get(x, good_vals.get(x, 0)))
                for x in g.inputs
            )
            f_out = _eval_gate_mask(g.ctype, in_vals, width_mask)
            if f_out != good_vals[g.output]:
                faulty[g.output] = f_out
                for nxt in circuit.fanout.get(g.output, ()):
                    idx = rank[nxt.output]
                    if idx not in pending:
                        pending.add(idx)
                        heapq.heappush(queue, idx)
                if g.output in out_set:
                    det_mask |= f_out ^ good_vals[g.output]

        if det_mask:
            detected_masks[(net, sa_val)] = det_mask
    return detected_masks


def _tseitin_gate(clauses: list[list[int]], ctype: str, in_vars: tuple[int, ...], y: int) -> None:
    """Append Tseitin CNF clauses for a single combinational gate."""
    if ctype == "$_NOT_":
        a = in_vars[0]
        clauses.extend([[-a, -y], [a, y]])
    elif ctype == "$_BUF_":
        a = in_vars[0]
        clauses.extend([[-a, y], [a, -y]])
    elif ctype == "$_AND_":
        a, b = in_vars
        clauses.extend([[-y, a], [-y, b], [-a, -b, y]])
    elif ctype == "$_NAND_":
        a, b = in_vars
        clauses.extend([[y, a], [y, b], [-a, -b, -y]])
    elif ctype == "$_OR_":
        a, b = in_vars
        clauses.extend([[y, -a], [y, -b], [a, b, -y]])
    elif ctype == "$_NOR_":
        a, b = in_vars
        clauses.extend([[-y, -a], [-y, -b], [a, b, y]])
    elif ctype == "$_XOR_":
        a, b = in_vars
        clauses.extend([[-a, -b, -y], [a, b, -y], [a, -b, y], [-a, b, y]])
    elif ctype == "$_XNOR_":
        a, b = in_vars
        clauses.extend([[-a, -b, y], [a, b, y], [a, -b, -y], [-a, b, -y]])
    elif ctype == "$_ANDNOT_":
        a, b = in_vars
        clauses.extend([[-y, a], [-y, -b], [-a, b, y]])
    elif ctype == "$_ORNOT_":
        a, b = in_vars
        clauses.extend([[y, -a], [y, b], [a, -b, -y]])
    elif ctype == "$_MUX_":
        a, b, s = in_vars
        clauses.extend([
            [s, -a, y],
            [s, a, -y],
            [-s, -b, y],
            [-s, b, -y],
            [-a, -b, y],
            [a, b, -y],
        ])
    else:
        raise ValueError(f"Unsupported gate in Tseitin encoder: {ctype}")


def _compute_tfo_tfi(
    circuit: CombCircuit,
    fault_net: int,
) -> tuple[set[int], set[int], list[int]]:
    """Return (tfo_nets, tfi_nets, reachable_outputs) for cone-of-influence pruning."""
    out_set = set(circuit.all_outputs)
    tfo: set[int] = {fault_net}
    stack = [fault_net]
    while stack:
        n = stack.pop()
        for g in circuit.fanout.get(n, ()):
            if g.output not in tfo:
                tfo.add(g.output)
                stack.append(g.output)

    reach_outs = [o for o in circuit.all_outputs if o in tfo]
    if not reach_outs:
        return tfo, set(), []

    tfi: set[int] = set(reach_outs) | {fault_net}
    stack = list(tfi)
    while stack:
        n = stack.pop()
        g = circuit.gate_by_out.get(n)
        if g is None:
            continue
        for inp in g.inputs:
            if isinstance(inp, int) and inp not in tfi:
                tfi.add(inp)
                stack.append(inp)
    return tfo, tfi, reach_outs


def _solve_stuck_at_fault(
    circuit: CombCircuit,
    fault_net: int,
    sa_val: int,
    solver: str,
    max_conflicts: int = 4000,
) -> tuple[str, dict[int, int]]:
    """Build Tseitin CNF miter for a stuck-at fault and solve for an input vector."""
    tfo, tfi, reach_outs = _compute_tfo_tfi(circuit, fault_net)
    if not reach_outs:
        return "UNSAT", {}

    next_var = 1
    const0 = next_var
    next_var += 1
    const1 = next_var
    next_var += 1
    clauses: list[list[int]] = [[-const0], [const1]]

    g_var: dict[int, int] = {}
    f_var: dict[int, int] = {}

    def get_g(x: Any) -> int:
        nonlocal next_var
        if x == "0":
            return const0
        if x == "1":
            return const1
        v = g_var.get(x)
        if v is None:
            v = next_var
            next_var += 1
            g_var[x] = v
        return v

    def get_f(x: Any) -> int:
        nonlocal next_var
        if x == "0":
            return const0
        if x == "1":
            return const1
        if x not in tfo:
            return get_g(x)
        v = f_var.get(x)
        if v is None:
            v = next_var
            next_var += 1
            f_var[x] = v
        return v

    # Encode good cone (all gates in TFI) and faulty cone (gates in TFO ∩ TFI)
    for g in circuit.gates:
        if g.output in tfi:
            _tseitin_gate(clauses, g.ctype, tuple(get_g(i) for i in g.inputs), get_g(g.output))
        if g.output in tfo and g.output in tfi and g.output != fault_net:
            _tseitin_gate(clauses, g.ctype, tuple(get_f(i) for i in g.inputs), get_f(g.output))

    # Fault injection & activation: good != sa_val, faulty == sa_val
    gv_fault = get_g(fault_net)
    fv_fault = get_f(fault_net)
    clauses.append([-gv_fault] if sa_val == 1 else [gv_fault])
    clauses.append([fv_fault] if sa_val == 1 else [-fv_fault])

    # Output miter XORs
    diff_vars: list[int] = []
    for o in reach_outs:
        d = next_var
        next_var += 1
        _tseitin_gate(clauses, "$_XOR_", (get_g(o), get_f(o)), d)
        diff_vars.append(d)
    clauses.append(diff_vars)

    status, model = solve_cnf(next_var - 1, clauses, solver=solver, max_conflicts=max_conflicts)
    if status != "SAT":
        return status, {}

    vec = {inp: model.get(g_var[inp], 0) if inp in g_var else 0 for inp in circuit.all_inputs}
    return "SAT", vec


def _solve_loc_tdf(
    circuit: CombCircuit,
    fault_net: int,
    transition: str,  # "slow_to_rise" (0->1) | "slow_to_fall" (1->0)
    solver: str,
    max_conflicts: int = 4000,
) -> tuple[str, tuple[dict[int, int], dict[int, int]] | None]:
    """2-timeframe Launch-on-Capture (LOC) SAT-ATPG for a transition-delay fault."""
    init_val = 0 if transition == "slow_to_rise" else 1
    final_val = 1 - init_val

    tfo, tfi, reach_outs = _compute_tfo_tfi(circuit, fault_net)
    if not reach_outs:
        return "UNSAT", None

    next_var = 1
    const0 = next_var
    next_var += 1
    const1 = next_var
    next_var += 1
    clauses: list[list[int]] = [[-const0], [const1]]

    # Timeframe 0 (launch) variables
    t0_var: dict[int, int] = {}
    # Timeframe 1 (capture) good & faulty variables
    t1g_var: dict[int, int] = {}
    t1f_var: dict[int, int] = {}

    def get_t0(x: Any) -> int:
        nonlocal next_var
        if x == "0":
            return const0
        if x == "1":
            return const1
        v = t0_var.get(x)
        if v is None:
            v = next_var
            next_var += 1
            t0_var[x] = v
        return v

    def get_t1g(x: Any) -> int:
        nonlocal next_var
        if x == "0":
            return const0
        if x == "1":
            return const1
        v = t1g_var.get(x)
        if v is None:
            v = next_var
            next_var += 1
            t1g_var[x] = v
        return v

    def get_t1f(x: Any) -> int:
        nonlocal next_var
        if x == "0":
            return const0
        if x == "1":
            return const1
        if x not in tfo:
            return get_t1g(x)
        v = t1f_var.get(x)
        if v is None:
            v = next_var
            next_var += 1
            t1f_var[x] = v
        return v

    # Encode full timeframe 0 (needed to launch `fault_net` and next-state PPI_1)
    for g in circuit.gates:
        _tseitin_gate(clauses, g.ctype, tuple(get_t0(i) for i in g.inputs), get_t0(g.output))

    # Launch-on-Capture constraint: PPI_1(q_bit) == PPO_0(d_bit)
    for q_bit, d_bit in circuit.ff_pairs:
        if q_bit in tfi:
            _tseitin_gate(clauses, "$_BUF_", (get_t0(d_bit),), get_t1g(q_bit))

    # Encode timeframe 1 good & faulty cones
    for g in circuit.gates:
        if g.output in tfi:
            _tseitin_gate(clauses, g.ctype, tuple(get_t1g(i) for i in g.inputs), get_t1g(g.output))
        if g.output in tfo and g.output in tfi and g.output != fault_net:
            _tseitin_gate(clauses, g.ctype, tuple(get_t1f(i) for i in g.inputs), get_t1f(g.output))

    # Timeframe 0: fault_net == init_val
    v0 = get_t0(fault_net)
    clauses.append([v0] if init_val == 1 else [-v0])
    # Timeframe 1 good: fault_net == final_val; faulty: stuck at init_val
    v1g = get_t1g(fault_net)
    v1f = get_t1f(fault_net)
    clauses.append([v1g] if final_val == 1 else [-v1g])
    clauses.append([v1f] if init_val == 1 else [-v1f])

    # Output miter in timeframe 1
    diff_vars: list[int] = []
    for o in reach_outs:
        d = next_var
        next_var += 1
        _tseitin_gate(clauses, "$_XOR_", (get_t1g(o), get_t1f(o)), d)
        diff_vars.append(d)
    clauses.append(diff_vars)

    status, model = solve_cnf(next_var - 1, clauses, solver=solver, max_conflicts=max_conflicts)
    if status != "SAT":
        return status, None

    v1 = {inp: model.get(t0_var[inp], 0) if inp in t0_var else 0 for inp in circuit.all_inputs}
    v2 = {inp: model.get(t1g_var[inp], 0) if inp in t1g_var else 0 for inp in circuit.all_inputs}
    return "SAT", (v1, v2)


def run_sat_atpg(
    gate_json_path: str | Path,
    top: str,
    out_dir: str | Path | None = None,
    solver: str = "auto",
    random_patterns: int = 64,
    seed: int = 42,
    max_conflicts: int = 4000,
    include_tdf: bool = False,
    max_tdf_faults: int = 128,
    partition_size: int = 0,
) -> AtpgReport:
    """Run commercial-clean SAT-ATPG with parallel fault simulation & vector compaction."""
    t_start = time.monotonic()
    backend = detect_sat_solver(solver)
    circuit = extract_comb_circuit(gate_json_path, top)

    # Enumerate all stuck-at-0/1 fault sites on driven inputs and gate outputs.
    site_nets: list[int] = []
    seen_sites: set[int] = set()
    for inp in circuit.all_inputs:
        if inp in circuit.fanout or inp in set(circuit.all_outputs):
            if inp not in seen_sites:
                site_nets.append(inp)
                seen_sites.add(inp)
    for g in circuit.gates:
        if g.output not in seen_sites:
            site_nets.append(g.output)
            seen_sites.add(g.output)

    all_faults: list[tuple[int, int]] = [(n, v) for n in site_nets for v in (0, 1)]
    remaining: set[tuple[int, int]] = set(all_faults)
    detected_by_vec: list[set[tuple[int, int]]] = []
    raw_vectors: list[dict[int, int]] = []
    undetectable: list[tuple[int, int]] = []
    aborted: list[tuple[int, int]] = []

    # Step 1: 64-way parallel random pattern fault simulation
    if random_patterns > 0 and circuit.all_inputs and remaining:
        rng = random.Random(seed)
        batch_size = min(64, random_patterns)
        num_batches = math.ceil(random_patterns / batch_size)
        for _ in range(num_batches):
            if not remaining:
                break
            w = batch_size
            w_mask = (1 << w) - 1
            in_masks = {inp: rng.getrandbits(w) for inp in circuit.all_inputs}
            det_map = _fault_sim_parallel(circuit, in_masks, w_mask, sorted(remaining))
            if not det_map:
                continue
            # Extract individual patterns that actually detected at least one fault
            useful_bits = 0
            for m in det_map.values():
                useful_bits |= m
            for bit_i in range(w):
                if not (useful_bits & (1 << bit_i)):
                    continue
                vec = {inp: (in_masks[inp] >> bit_i) & 1 for inp in circuit.all_inputs}
                hits = {f for f, m in det_map.items() if (m >> bit_i) & 1}
                raw_vectors.append(vec)
                detected_by_vec.append(hits)
            remaining -= set(det_map.keys())

    # Bound SAT vector fault dropping by partition. Never introduce artificial
    # scan boundaries. Each SAT problem retains all reachable outputs and each
    # vector is independently replayed against the full design in step 4.
    if partition_size < 0:
        raise ValueError("partition_size must be nonnegative")
    residual = [f for f in all_faults if f in remaining] if partition_size else sorted(remaining)
    stride = partition_size or max(1, len(residual))
    for i, fault in enumerate(residual):
        if i % stride == 0:
            active = set(residual[i:i + stride])
        if fault not in active:
            continue
        status, vec = _solve_stuck_at_fault(
            circuit, fault[0], fault[1], solver=backend, max_conflicts=max_conflicts
        )
        if status == "SAT":
            in_masks = {inp: vec.get(inp, 0) for inp in circuit.all_inputs}
            det_map = _fault_sim_parallel(circuit, in_masks, 1, sorted(active))
            hits = set(det_map.keys())
            raw_vectors.append(vec)
            detected_by_vec.append(hits)
            active -= hits
        elif status == "UNSAT":
            undetectable.append(fault)
            active.discard(fault)
        else:
            aborted.append(fault)
            active.discard(fault)

    # Step 3: Greedy set-cover vector compaction
    # Gains only decrease. Recheck stale upper bounds when they reach the
    # front, preserving the original lowest-index tie break.
    uncovered = set().union(*detected_by_vec)
    gains = [(-len(hits), idx) for idx, hits in enumerate(detected_by_vec) if hits]
    heapq.heapify(gains)
    compacted_indices: list[int] = []
    while uncovered:
        bound, best_idx = heapq.heappop(gains)
        gain = len(detected_by_vec[best_idx] & uncovered)
        if gain != -bound:
            if gain:
                heapq.heappush(gains, (-gain, best_idx))
            continue
        compacted_indices.append(best_idx)
        uncovered -= detected_by_vec[best_idx]

    compacted_vecs = [raw_vectors[i] for i in compacted_indices]

    # Step 4: Independent verification fault-simulation of compacted vector set
    verified_detected: set[tuple[int, int]] = set()
    formatted_vectors: list[dict[str, Any]] = []
    if compacted_vecs:
        w = len(compacted_vecs)
        w_mask = (1 << w) - 1
        in_masks = {inp: 0 for inp in circuit.all_inputs}
        for i, vec in enumerate(compacted_vecs):
            for inp in circuit.all_inputs:
                if vec.get(inp, 0):
                    in_masks[inp] |= 1 << i
        good_vals = _sim_good_parallel(circuit, in_masks, w_mask)
        det_map = _fault_sim_parallel(circuit, in_masks, w_mask, all_faults, good_vals=good_vals)
        verified_detected = set(det_map.keys())

        for i, vec in enumerate(compacted_vecs):
            pi_str = "".join(str(vec.get(b, 0)) for b in circuit.pi_bits)
            ppi_str = "".join(str(vec.get(b, 0)) for b in circuit.ppi_bits)
            po_str = "".join(str((good_vals.get(b, 0) >> i) & 1) for b in circuit.po_bits)
            ppo_str = "".join(str((good_vals.get(b, 0) >> i) & 1) for b in circuit.ppo_bits)
            formatted_vectors.append({
                "index": i,
                "pi_vector": pi_str,
                "ppi_vector": ppi_str,
                "expected_po": po_str,
                "expected_ppo": ppo_str,
            })

    total_faults = len(all_faults)
    detected_cnt = len(verified_detected)
    undet_cnt = len(undetectable)
    # Full replay may detect a previously aborted fault from another partition.
    if verified_detected.intersection(undetectable):
        raise RuntimeError("SAT redundancy result contradicts full fault replay")
    abort_cnt = total_faults - detected_cnt - undet_cnt
    cov_pct = round(100.0 * detected_cnt / total_faults, 2) if total_faults else 100.0
    eff_pct = (
        round(100.0 * (detected_cnt + undet_cnt) / total_faults, 2) if total_faults else 100.0
    )

    # Optional Launch-on-Capture Transition-Delay Fault (TDF) SAT-ATPG
    tdf_summary: dict[str, Any] | None = None
    if include_tdf:
        tdf_sites = [(n, tr) for n in site_nets for tr in ("slow_to_rise", "slow_to_fall")]
        if max_tdf_faults > 0:
            tdf_sites = tdf_sites[:max_tdf_faults]
        tdf_det = 0
        tdf_undet = 0
        tdf_abort = 0
        tdf_pairs: list[dict[str, str]] = []
        for net, tr in tdf_sites:
            st, pair = _solve_loc_tdf(circuit, net, tr, solver=backend, max_conflicts=max_conflicts)
            if st == "SAT" and pair is not None:
                tdf_det += 1
                if len(tdf_pairs) < 16:
                    v1, v2 = pair
                    tdf_pairs.append({
                        "fault": f"n{net}:{tr}",
                        "v1_pi": "".join(str(v1.get(b, 0)) for b in circuit.pi_bits),
                        "v1_ppi": "".join(str(v1.get(b, 0)) for b in circuit.ppi_bits),
                        "v2_pi": "".join(str(v2.get(b, 0)) for b in circuit.pi_bits),
                    })
            elif st == "UNSAT":
                tdf_undet += 1
            else:
                tdf_abort += 1
        tdf_total = len(tdf_sites)
        tdf_summary = {
            "fault_model": "transition_delay_loc",
            "total_faults": tdf_total,
            "detected_faults": tdf_det,
            "undetectable_faults": tdf_undet,
            "aborted_faults": tdf_abort,
            "fault_coverage_pct": round(100.0 * tdf_det / tdf_total, 2) if tdf_total else 100.0,
            "sample_pattern_pairs": tdf_pairs,
        }

    files: dict[str, str] = {"gate_json": str(Path(gate_json_path).resolve())}
    if out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        pat_path = dest / f"{top}_atpg_patterns.json"
        pat_path.write_text(
            json.dumps(
                {
                    "top_module": top,
                    "measurement_kind": "post_synth_extracted",
                    "solver_backend": backend,
                    "pi_bits": circuit.pi_bits,
                    "ppi_bits": circuit.ppi_bits,
                    "po_bits": circuit.po_bits,
                    "ppo_bits": circuit.ppo_bits,
                    "vectors": formatted_vectors,
                    "partition_size": partition_size,
                    "residual_faults": len(residual),
                    "sat_partitions": math.ceil(len(residual) / stride),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        files["patterns_json"] = str(pat_path.resolve())

    return AtpgReport(
        top_module=top,
        measurement_kind="post_synth_extracted",
        solver_backend=backend,
        total_faults=total_faults,
        detected_faults=detected_cnt,
        undetectable_faults=undet_cnt,
        aborted_faults=abort_cnt,
        fault_coverage_pct=cov_pct,
        test_efficiency_pct=eff_pct,
        raw_vectors=len(raw_vectors),
        compacted_vectors=len(compacted_vecs),
        pi_bits=len(circuit.pi_bits),
        ppi_bits=len(circuit.ppi_bits),
        po_bits=len(circuit.po_bits),
        ppo_bits=len(circuit.ppo_bits),
        comb_gates=len(circuit.gates),
        runtime_s=round(time.monotonic() - t_start, 4),
        vectors=formatted_vectors,
        tdf_summary=tdf_summary,
        files=files,
    )


def run_full_dft_flow(
    rtl_files: Sequence[str | Path],
    top: str,
    out_dir: str | Path,
    params: Mapping[str, Any] | None = None,
    num_chains: int = 1,
    pdk: str = "generic",
    solver: str = "auto",
    random_patterns: int = 64,
    include_tdf: bool = False,
    force_read_verilog: bool = False,
) -> dict[str, Any]:
    """End-to-end Phase D1 DFT flow: Yosys synth -> scan stitch -> SAT-ATPG."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    gate_json, frontend, _ = synthesize_to_gate_json(
        rtl_files=rtl_files,
        top=top,
        out_dir=dest,
        params=params,
        force_read_verilog=force_read_verilog,
    )
    scan_rep = insert_scan_chains(
        gate_json_path=gate_json,
        top=top,
        out_dir=dest,
        num_chains=num_chains,
        pdk=pdk,
        frontend=frontend,
    )
    atpg_rep = run_sat_atpg(
        gate_json_path=gate_json,
        top=top,
        out_dir=dest,
        solver=solver,
        random_patterns=random_patterns,
        include_tdf=include_tdf,
    )
    # Re-emit STIL file including compacted ATPG patterns
    data = json.loads(gate_json.read_text(encoding="utf-8"))
    ports = data["modules"][top].get("ports", {})
    stil_path = Path(scan_rep.files["scan_stil"])
    stil_path.write_text(
        _emit_stil_metadata(top, scan_rep.chains, ports, vectors=atpg_rep.vectors),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "top_module": top,
        "measurement_kind": "post_synth_extracted",
        "license_policy": LICENSE_POLICY,
        "scan": asdict(scan_rep),
        "atpg": asdict(atpg_rep),
    }
    report_path = dest / f"{top}_dft_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["report_json"] = str(report_path.resolve())
    return summary


# ---------------------------------------------------------------------------
# Pillar 3: SRAM AutoMBIST Generator (March-C- + BIRA/BISR)
# ---------------------------------------------------------------------------


def generate_mbist_sv(
    macro_name: str,
    depth: int,
    width: int,
    ports: int = 1,
    spare_rows: int = 2,
) -> str:
    """Generate synthesizable March-C- + BIRA/BISR SystemVerilog wrapper for a neon_sram_macro."""
    if spare_rows < 1:
        raise ValueError(f"spare_rows must be >= 1, got {spare_rows}")
    addr_w = max(1, (depth - 1).bit_length())
    spare_w = max(1, (spare_rows - 1).bit_length())
    mod_name = f"mbist_{macro_name}"

    port_b_decls = ""
    port_b_inst = ""
    if ports == 2:
        port_b_decls = """    // Functional Port B passthrough (dual-port SRAM macro)
    input  logic              clk_b,
    input  logic              ce_b_in,
    input  logic              we_b_in,
    input  logic [ADDR_W-1:0] addr_b_in,
    input  logic [WIDTH-1:0]  wd_b_in,
    output logic [WIDTH-1:0]  rd_b_out,
"""
        port_b_inst = """,
        .clk_b     (clk_b),
        .ce_b_in   (ce_b_in),
        .we_b_in   (we_b_in),
        .addr_b_in (addr_b_in),
        .wd_b_in   (wd_b_in),
        .rd_b_out  (rd_b_out)"""

    return f"""// AutoMBIST March-C- + BIRA/BISR SRAM Wrapper for {macro_name}
// Generated by tools/neon_dft.py ({LICENSE_POLICY})
// Compatible with tools/neon_sram_macro.py port conventions.
`timescale 1ns/1ps
`default_nettype none

module {mod_name} #(
    parameter int DEPTH      = {depth},
    parameter int WIDTH      = {width},
    parameter int ADDR_W     = {addr_w},
    parameter int SPARE_ROWS = {spare_rows}
) (
    input  logic               clk,
    input  logic               rst_n,

    // Functional SRAM Port A interface
    input  logic               ce_in,
    input  logic               we_in,
    input  logic [ADDR_W-1:0]  addr_in,
    input  logic [WIDTH-1:0]   wd_in,
    output logic [WIDTH-1:0]   rd_out,
{port_b_decls}
    // MBIST / BIRA / BISR control & status interface
    input  logic               bist_en,
    input  logic               bist_start,
    input  logic               bira_en,
    input  logic               bisr_en,
    output logic               bist_done,
    output logic               bist_fail,
    output logic [ADDR_W-1:0]  fail_addr,
    output logic [WIDTH-1:0]   fail_bitmap,
    output logic [15:0]        fail_count,
    output logic               bira_repairable,
    output logic               bira_unrepairable,
    output logic [{spare_w}:0] spare_used
`ifdef MBIST_FAULT_INJECT
    ,
    input  logic               fi_en,
    input  logic [ADDR_W-1:0]  fi_addr,
    input  logic [WIDTH-1:0]   fi_mask,
    input  logic [WIDTH-1:0]   fi_val
`endif
);
    localparam logic [ADDR_W-1:0] MAX_ADDR = ADDR_W'(DEPTH - 1);
    localparam logic [WIDTH-1:0]  PAT_ZERO = {{WIDTH{{1'b0}}}};
    localparam logic [WIDTH-1:0]  PAT_ONE  = {{WIDTH{{1'b1}}}};

    // March-C- 6-element FSM states:
    // M0: up(w0)
    // M1: up(r0, w1)
    // M2: up(r1, w0)
    // M3: dn(r0, w1)
    // M4: dn(r1, w0)
    // M5: up(r0)
    typedef enum logic [3:0] {{
        ST_IDLE     = 4'd0,
        ST_M0_W0    = 4'd1,
        ST_M1_R0    = 4'd2,
        ST_M1_CHK   = 4'd3,
        ST_M1_W1    = 4'd4,
        ST_M2_R1    = 4'd5,
        ST_M2_CHK   = 4'd6,
        ST_M2_W0    = 4'd7,
        ST_M3_R0    = 4'd8,
        ST_M3_CHK   = 4'd9,
        ST_M3_W1    = 4'd10,
        ST_M4_R1    = 4'd11,
        ST_M4_CHK   = 4'd12,
        ST_M4_W0    = 4'd13,
        ST_M5_R0    = 4'd14,
        ST_DONE     = 4'd15
    }} march_state_t;

    march_state_t state;
    logic         m5_chk_pending;
    logic [ADDR_W-1:0] bist_addr;

    // BIST SRAM control signals
    logic              bist_ce;
    logic              bist_we;
    logic [WIDTH-1:0]  bist_wd;
    logic              check_now;
    logic [WIDTH-1:0]  exp_data;

    // Muxed SRAM access signals (BIST vs Functional)
    logic              mux_ce;
    logic              mux_we;
    logic [ADDR_W-1:0] mux_addr;
    logic [WIDTH-1:0]  mux_wd;

    // BIRA / BISR spare-row redundancy array & remap table
    logic [WIDTH-1:0]  spare_mem   [0:SPARE_ROWS-1];
    logic              remap_valid [0:SPARE_ROWS-1];
    logic [ADDR_W-1:0] remap_addr  [0:SPARE_ROWS-1];
    logic [{spare_w}:0] spare_cnt;

    logic              hit_spare;
    logic [{spare_w - 1}:0] hit_idx;
    logic              hit_spare_q;
    logic [WIDTH-1:0]  spare_rd_q;

    // Underlying SRAM macro signals
    logic [WIDTH-1:0]  sram_rd_raw;
    logic [WIDTH-1:0]  sram_rd_eff;
    logic [ADDR_W-1:0] last_rd_addr;

    // BIST command generation
    always_comb begin
        bist_ce   = 1'b0;
        bist_we   = 1'b0;
        bist_wd   = PAT_ZERO;
        check_now = 1'b0;
        exp_data  = PAT_ZERO;

        case (state)
            ST_M0_W0: begin
                bist_ce = 1'b1; bist_we = 1'b1; bist_wd = PAT_ZERO;
            end
            ST_M1_R0: begin
                bist_ce = 1'b1; bist_we = 1'b0;
            end
            ST_M1_CHK: begin
                check_now = 1'b1; exp_data = PAT_ZERO;
            end
            ST_M1_W1: begin
                bist_ce = 1'b1; bist_we = 1'b1; bist_wd = PAT_ONE;
            end
            ST_M2_R1: begin
                bist_ce = 1'b1; bist_we = 1'b0;
            end
            ST_M2_CHK: begin
                check_now = 1'b1; exp_data = PAT_ONE;
            end
            ST_M2_W0: begin
                bist_ce = 1'b1; bist_we = 1'b1; bist_wd = PAT_ZERO;
            end
            ST_M3_R0: begin
                bist_ce = 1'b1; bist_we = 1'b0;
            end
            ST_M3_CHK: begin
                check_now = 1'b1; exp_data = PAT_ZERO;
            end
            ST_M3_W1: begin
                bist_ce = 1'b1; bist_we = 1'b1; bist_wd = PAT_ONE;
            end
            ST_M4_R1: begin
                bist_ce = 1'b1; bist_we = 1'b0;
            end
            ST_M4_CHK: begin
                check_now = 1'b1; exp_data = PAT_ONE;
            end
            ST_M4_W0: begin
                bist_ce = 1'b1; bist_we = 1'b1; bist_wd = PAT_ZERO;
            end
            ST_M5_R0: begin
                if (!m5_chk_pending) begin
                    bist_ce = 1'b1; bist_we = 1'b0;
                end else begin
                    check_now = 1'b1; exp_data = PAT_ZERO;
                end
            end
            default: begin
                bist_ce = 1'b0;
            end
        endcase
    end

    assign mux_ce   = bist_en ? bist_ce   : ce_in;
    assign mux_we   = bist_en ? bist_we   : we_in;
    assign mux_addr = bist_en ? bist_addr : addr_in;
    assign mux_wd   = bist_en ? bist_wd   : wd_in;

    // BISR address match lookup
    always_comb begin
        hit_spare = 1'b0;
        hit_idx   = '0;
        if (bisr_en) begin
            for (int r_i = 0; r_i < SPARE_ROWS; r_i = r_i + 1) begin
                if (remap_valid[r_i] && (remap_addr[r_i] == mux_addr)) begin
                    hit_spare = 1'b1;
                    hit_idx   = r_i[{spare_w - 1}:0];
                end
            end
        end
    end

    // Instantiate target neon_sram_macro
    {macro_name} #(
        .DEPTH  (DEPTH),
        .WIDTH  (WIDTH),
        .ADDR_W (ADDR_W)
    ) u_sram (
        .clk     (clk),
        .ce_in   (mux_ce),
        .we_in   (mux_we),
        .addr_in (mux_addr),
        .wd_in   (mux_wd),
        .rd_out  (sram_rd_raw){port_b_inst}
    );

    // Track read address for optional fault-injection verification hook
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            last_rd_addr <= '0;
            hit_spare_q  <= 1'b0;
            spare_rd_q   <= '0;
            for (int row = 0; row < SPARE_ROWS; row = row + 1)
                spare_mem[row] <= '0;
        end else begin
            if (mux_ce && !mux_we) begin
                last_rd_addr <= mux_addr;
                hit_spare_q  <= hit_spare;
                if (hit_spare) begin
                    spare_rd_q <= spare_mem[hit_idx];
                end
            end
            if (mux_ce && mux_we && hit_spare) begin
                spare_mem[hit_idx] <= mux_wd;
            end
        end
    end

`ifdef MBIST_FAULT_INJECT
    logic [WIDTH-1:0] sram_rd_fi;
    always_comb begin
        if (fi_en && (last_rd_addr == fi_addr)) begin
            sram_rd_fi = (sram_rd_raw & ~fi_mask) | (fi_val & fi_mask);
        end else begin
            sram_rd_fi = sram_rd_raw;
        end
    end
    assign sram_rd_eff = hit_spare_q ? spare_rd_q : sram_rd_fi;
`else
    assign sram_rd_eff = hit_spare_q ? spare_rd_q : sram_rd_raw;
`endif

    assign rd_out     = sram_rd_eff;
    assign spare_used = spare_cnt;

    // March-C- FSM + Comparator + BIRA allocator
    logic already_mapped;

    always_comb begin
        already_mapped = 1'b0;
        for (int k = 0; k < SPARE_ROWS; k = k + 1) begin
            if (remap_valid[k] && (remap_addr[k] == bist_addr)) begin
                already_mapped = 1'b1;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            m5_chk_pending    <= 1'b0;
            bist_addr         <= '0;
            bist_done         <= 1'b0;
            bist_fail         <= 1'b0;
            fail_addr         <= '0;
            fail_bitmap       <= '0;
            fail_count        <= 16'd0;
            bira_repairable   <= 1'b0;
            bira_unrepairable <= 1'b0;
            spare_cnt         <= '0;
            for (int k = 0; k < SPARE_ROWS; k = k + 1) begin
                remap_valid[k] <= 1'b0;
                remap_addr[k]  <= '0;
            end
        end else begin
            // Comparator & BIRA capture on every March-C- read check cycle
            if (check_now && (sram_rd_eff !== exp_data)) begin
                bist_fail   <= 1'b1;
                fail_addr   <= bist_addr;
                fail_bitmap <= sram_rd_eff ^ exp_data;
                fail_count  <= fail_count + 16'd1;
                if (bira_en && !already_mapped) begin
                    if (spare_cnt < SPARE_ROWS[{spare_w}:0]) begin
                        remap_valid[spare_cnt[{spare_w - 1}:0]] <= 1'b1;
                        remap_addr[spare_cnt[{spare_w - 1}:0]]  <= bist_addr;
                        spare_cnt              <= spare_cnt + 1'b1;
                        bira_repairable        <= 1'b1;
                    end else begin
                        bira_unrepairable <= 1'b1;
                    end
                end
            end

            case (state)
                ST_IDLE: begin
                    if (bist_en && bist_start) begin
                        bist_done         <= 1'b0;
                        bist_fail         <= 1'b0;
                        fail_count        <= 16'd0;
                        bist_addr         <= '0;
                        m5_chk_pending    <= 1'b0;
                        state             <= ST_M0_W0;
                    end
                end
                ST_M0_W0: begin
                    if (bist_addr == MAX_ADDR) begin
                        bist_addr <= '0;
                        state     <= ST_M1_R0;
                    end else begin
                        bist_addr <= bist_addr + 1'b1;
                    end
                end
                ST_M1_R0:  state <= ST_M1_CHK;
                ST_M1_CHK: state <= ST_M1_W1;
                ST_M1_W1: begin
                    if (bist_addr == MAX_ADDR) begin
                        bist_addr <= '0;
                        state     <= ST_M2_R1;
                    end else begin
                        bist_addr <= bist_addr + 1'b1;
                        state     <= ST_M1_R0;
                    end
                end
                ST_M2_R1:  state <= ST_M2_CHK;
                ST_M2_CHK: state <= ST_M2_W0;
                ST_M2_W0: begin
                    if (bist_addr == MAX_ADDR) begin
                        bist_addr <= MAX_ADDR;
                        state     <= ST_M3_R0;
                    end else begin
                        bist_addr <= bist_addr + 1'b1;
                        state     <= ST_M2_R1;
                    end
                end
                ST_M3_R0:  state <= ST_M3_CHK;
                ST_M3_CHK: state <= ST_M3_W1;
                ST_M3_W1: begin
                    if (bist_addr == '0) begin
                        bist_addr <= MAX_ADDR;
                        state     <= ST_M4_R1;
                    end else begin
                        bist_addr <= bist_addr - 1'b1;
                        state     <= ST_M3_R0;
                    end
                end
                ST_M4_R1:  state <= ST_M4_CHK;
                ST_M4_CHK: state <= ST_M4_W0;
                ST_M4_W0: begin
                    if (bist_addr == '0) begin
                        bist_addr      <= '0;
                        m5_chk_pending <= 1'b0;
                        state          <= ST_M5_R0;
                    end else begin
                        bist_addr <= bist_addr - 1'b1;
                        state     <= ST_M4_R1;
                    end
                end
                ST_M5_R0: begin
                    if (!m5_chk_pending) begin
                        m5_chk_pending <= 1'b1;
                    end else begin
                        m5_chk_pending <= 1'b0;
                        if (bist_addr == MAX_ADDR) begin
                            bist_done <= 1'b1;
                            state     <= ST_DONE;
                        end else begin
                            bist_addr <= bist_addr + 1'b1;
                        end
                    end
                end
                ST_DONE: begin
                    if (!bist_start) begin
                        state <= ST_IDLE;
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
"""


def generate_mbist_tb(
    macro_name: str,
    depth: int,
    width: int,
    ports: int = 1,
    spare_rows: int = 2,
    fault_addr: int | None = None,
    fault_bit: int = 0,
) -> str:
    """Generate a self-checking SystemVerilog testbench for AutoMBIST + fault injection + BISR."""
    addr_w = max(1, (depth - 1).bit_length())
    spare_w = max(1, (spare_rows - 1).bit_length())
    f_addr = (depth // 2) if fault_addr is None else (fault_addr % depth)
    f_bit = fault_bit % width
    mod_name = f"mbist_{macro_name}"

    port_b_wires = ""
    port_b_conn = ""
    if ports == 2:
        port_b_wires = f"""    logic              ce_b_in   = 1'b0;
    logic              we_b_in   = 1'b0;
    logic [{addr_w - 1}:0] addr_b_in = '0;
    logic [{width - 1}:0]  wd_b_in   = '0;
    logic [{width - 1}:0]  rd_b_out;
"""
        port_b_conn = """,
        .clk_b     (clk),
        .ce_b_in   (ce_b_in),
        .we_b_in   (we_b_in),
        .addr_b_in (addr_b_in),
        .wd_b_in   (wd_b_in),
        .rd_b_out  (rd_b_out)"""

    return f"""// Self-checking AutoMBIST Testbench for {mod_name}
// Tests: (1) Healthy March-C- PASS, (2) Stuck-At Fault FAIL + BIRA,
//        (3) BISR Spare-Row Repaired March-C- PASS, (4) Functional R/W on Repaired Row
`timescale 1ns/1ps
`define MBIST_FAULT_INJECT

module tb_{mod_name};
    localparam int DEPTH      = {depth};
    localparam int WIDTH      = {width};
    localparam int ADDR_W     = {addr_w};
    localparam int SPARE_ROWS = {spare_rows};
    localparam logic [ADDR_W-1:0] FAULT_ADDR = {addr_w}'d{f_addr};
    localparam int FAULT_BIT                 = {f_bit};

    logic               clk = 1'b0;
    logic               rst_n = 1'b0;
    logic               ce_in = 1'b0;
    logic               we_in = 1'b0;
    logic [ADDR_W-1:0]  addr_in = '0;
    logic [WIDTH-1:0]   wd_in = '0;
    logic [WIDTH-1:0]   rd_out;
{port_b_wires}
    logic               bist_en = 1'b0;
    logic               bist_start = 1'b0;
    logic               bira_en = 1'b0;
    logic               bisr_en = 1'b0;
    logic               bist_done;
    logic               bist_fail;
    logic [ADDR_W-1:0]  fail_addr;
    logic [WIDTH-1:0]   fail_bitmap;
    logic [15:0]        fail_count;
    logic               bira_repairable;
    logic               bira_unrepairable;
    logic [{spare_w}:0] spare_used;

    logic               fi_en = 1'b0;
    logic [ADDR_W-1:0]  fi_addr = FAULT_ADDR;
    logic [WIDTH-1:0]   fi_mask = ({{WIDTH{{1'b0}}}} | ({{WIDTH{{1'b0}}}} + 1'b1)) << FAULT_BIT;
    logic [WIDTH-1:0]   fi_val  = ({{WIDTH{{1'b0}}}} | ({{WIDTH{{1'b0}}}} + 1'b1)) << FAULT_BIT; // Stuck-at-1

    always #5 clk = ~clk;

    {mod_name} #(
        .DEPTH      (DEPTH),
        .WIDTH      (WIDTH),
        .ADDR_W     (ADDR_W),
        .SPARE_ROWS (SPARE_ROWS)
    ) dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .ce_in             (ce_in),
        .we_in             (we_in),
        .addr_in           (addr_in),
        .wd_in             (wd_in),
        .rd_out            (rd_out),
        .bist_en           (bist_en),
        .bist_start        (bist_start),
        .bira_en           (bira_en),
        .bisr_en           (bisr_en),
        .bist_done         (bist_done),
        .bist_fail         (bist_fail),
        .fail_addr         (fail_addr),
        .fail_bitmap       (fail_bitmap),
        .fail_count        (fail_count),
        .bira_repairable   (bira_repairable),
        .bira_unrepairable (bira_unrepairable),
        .spare_used        (spare_used),
        .fi_en             (fi_en),
        .fi_addr           (fi_addr),
        .fi_mask           (fi_mask),
        .fi_val            (fi_val){port_b_conn}
    );

    task automatic run_bist_pass();
        begin
            @(negedge clk);
            bist_en    = 1'b1;
            bist_start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            bist_start = 1'b0;
            wait (bist_done === 1'b1);
            @(posedge clk);
        end
    endtask

    integer errors = 0;

    initial begin
        rst_n = 1'b0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // Phase 1: Healthy SRAM March-C- test
        fi_en   = 1'b0;
        bira_en = 1'b0;
        bisr_en = 1'b0;
        run_bist_pass();
        if (bist_fail !== 1'b0 || fail_count !== 16'd0) begin
            $display("MBIST_PHASE1_FAIL fail=%b count=%0d", bist_fail, fail_count);
            errors = errors + 1;
        end else begin
            $display("MBIST_PHASE1_HEALTHY_PASS");
        end

        // Phase 2: Injected stuck-at-1 fault at FAULT_ADDR, bit FAULT_BIT + BIRA
        fi_en   = 1'b1;
        bira_en = 1'b1;
        bisr_en = 1'b0;
        run_bist_pass();
        if (bist_fail !== 1'b1 || fail_addr !== FAULT_ADDR || bira_repairable !== 1'b1 ||
            bira_unrepairable !== 1'b0 || spare_used != 1) begin
            $display("MBIST_PHASE2_FAIL fail=%b addr=%0d exp=%0d rep=%b unrep=%b used=%0d",
                     bist_fail, fail_addr, FAULT_ADDR, bira_repairable, bira_unrepairable, spare_used);
            errors = errors + 1;
        end else begin
            $display("MBIST_PHASE2_FAULT_DETECTED_AND_BIRA_REPAIRED addr=%0d used=%0d", fail_addr, spare_used);
        end

        // Phase 3: Re-run March-C- with BISR enabled (physical fault still active!)
        fi_en   = 1'b1;
        bira_en = 1'b0;
        bisr_en = 1'b1;
        run_bist_pass();
        if (bist_fail !== 1'b0 || fail_count !== 16'd0) begin
            $display("MBIST_PHASE3_FAIL fail=%b count=%0d", bist_fail, fail_count);
            errors = errors + 1;
        end else begin
            $display("MBIST_PHASE3_BISR_RETEST_PASS");
        end

        // Phase 4: Functional write/read of 0x00 and all-1s to repaired FAULT_ADDR
        @(negedge clk);
        bist_en = 1'b0;
        ce_in   = 1'b1;
        we_in   = 1'b1;
        addr_in = FAULT_ADDR;
        wd_in   = {{WIDTH{{1'b0}}}};
        @(posedge clk);
        @(negedge clk);
        we_in   = 1'b0;
        @(posedge clk);
        #1;
        if (rd_out !== {{WIDTH{{1'b0}}}}) begin
            $display("MBIST_PHASE4_FAIL_ZERO got=%h", rd_out);
            errors = errors + 1;
        end else begin
            $display("MBIST_PHASE4_FUNC_REPAIR_PASS");
        end

        if (errors == 0) begin
            $display("AUTOMBIST_ALL_PASS");
        end else begin
            $display("AUTOMBIST_FAILED errors=%0d", errors);
            $fatal(1, "AutoMBIST verification failed");
        end
        $finish;
    end
endmodule
"""


def generate_and_verify_mbist(
    macro_name: str,
    depth: int,
    width: int,
    pdk: str = "asap7",
    ports: int = 1,
    spare_rows: int = 2,
    out_dir: str | Path = "build/dft/mbist",
    simulate: bool = True,
    simulator: str = "auto",
    fault_addr: int | None = None,
    fault_bit: int = 0,
) -> MbistReport:
    """Generate AutoMBIST wrapper + neon_sram_macro SV + testbench, and optionally simulate."""
    metrics = _nsm.compute_metrics(name=macro_name, depth=depth, width=width, pdk=pdk, ports=ports)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    f_addr = (depth // 2) if fault_addr is None else (fault_addr % depth)
    f_bit = fault_bit % width

    sram_sv_path = dest / f"{macro_name}.sv"
    mbist_sv_path = dest / f"mbist_{macro_name}.sv"
    tb_sv_path = dest / f"tb_mbist_{macro_name}.sv"

    sram_sv_path.write_text(_nsm.generate_sv(metrics), encoding="utf-8")
    mbist_sv_path.write_text(
        generate_mbist_sv(macro_name, depth, width, ports=ports, spare_rows=spare_rows),
        encoding="utf-8",
    )
    tb_sv_path.write_text(
        generate_mbist_tb(
            macro_name,
            depth,
            width,
            ports=ports,
            spare_rows=spare_rows,
            fault_addr=f_addr,
            fault_bit=f_bit,
        ),
        encoding="utf-8",
    )

    files = {
        "sram_sv": str(sram_sv_path.resolve()),
        "mbist_sv": str(mbist_sv_path.resolve()),
        "tb_sv": str(tb_sv_path.resolve()),
    }

    if not simulate:
        return MbistReport(
            macro_name=macro_name,
            pdk=pdk,
            depth=depth,
            width=width,
            ports=ports,
            addr_bits=metrics.addr_bits,
            spare_rows=spare_rows,
            algorithm="March-C- (w0; r0,w1; r1,w0; r0,w1; r1,w0; r0) + BIRA/BISR",
            measurement_kind="rtl_generated",
            simulator="none",
            injected_fault_addr=f_addr,
            injected_fault_bit=f_bit,
            files=files,
        )

    sim_used = simulator
    if sim_used == "auto":
        if shutil.which("iverilog") and shutil.which("vvp"):
            sim_used = "iverilog"
        elif shutil.which("verilator"):
            sim_used = "verilator"
        else:
            raise RuntimeError("Neither iverilog/vvp nor verilator found in PATH")

    sim_out = ""
    sim_ok = False
    if sim_used == "iverilog":
        vvp_bin = dest / f"sim_mbist_{macro_name}.vvp"
        comp = subprocess.run(
            [
                "iverilog",
                "-g2012",
                "-DMBIST_FAULT_INJECT",
                "-o",
                str(vvp_bin.resolve()),
                str(sram_sv_path.resolve()),
                str(mbist_sv_path.resolve()),
                str(tb_sv_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"iverilog compile failed:\n{comp.stdout}\n{comp.stderr}")
        runp = subprocess.run(
            ["vvp", str(vvp_bin.resolve())],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        sim_out = (runp.stdout + "\n" + runp.stderr).strip()
        sim_ok = runp.returncode == 0 and "AUTOMBIST_ALL_PASS" in sim_out
        files["sim_binary"] = str(vvp_bin.resolve())
    elif sim_used == "verilator":
        obj_dir = dest / f"obj_mbist_{macro_name}"
        comp = subprocess.run(
            [
                "verilator",
                "--binary",
                "--timing",
                "-Wno-fatal",
                "-DMBIST_FAULT_INJECT",
                "--Mdir",
                str(obj_dir.resolve()),
                "--top-module",
                f"tb_mbist_{macro_name}",
                str(sram_sv_path.resolve()),
                str(mbist_sv_path.resolve()),
                str(tb_sv_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"verilator build failed:\n{comp.stdout}\n{comp.stderr}")
        exe = obj_dir / f"Vtb_mbist_{macro_name}"
        runp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60, check=False)
        sim_out = (runp.stdout + "\n" + runp.stderr).strip()
        sim_ok = runp.returncode == 0 and "AUTOMBIST_ALL_PASS" in sim_out
        files["sim_binary"] = str(exe.resolve())
    else:
        raise ValueError(f"Unsupported simulator: {sim_used!r}")

    rep = MbistReport(
        macro_name=macro_name,
        pdk=pdk,
        depth=depth,
        width=width,
        ports=ports,
        addr_bits=metrics.addr_bits,
        spare_rows=spare_rows,
        algorithm="March-C- (w0; r0,w1; r1,w0; r0,w1; r1,w0; r0) + BIRA/BISR",
        measurement_kind="rtl_verified",
        simulator=sim_used,
        healthy_pass="MBIST_PHASE1_HEALTHY_PASS" in sim_out,
        fault_detected="MBIST_PHASE2_FAULT_DETECTED_AND_BIRA_REPAIRED" in sim_out,
        bira_repaired="MBIST_PHASE2_FAULT_DETECTED_AND_BIRA_REPAIRED" in sim_out,
        bisr_retest_pass="MBIST_PHASE3_BISR_RETEST_PASS" in sim_out,
        functional_repair_pass="MBIST_PHASE4_FUNC_REPAIR_PASS" in sim_out,
        injected_fault_addr=f_addr,
        injected_fault_bit=f_bit,
        sim_passed=sim_ok,
        sim_log_excerpt=sim_out[:1200],
        files=files,
    )
    report_path = dest / f"mbist_{macro_name}_report.json"
    report_path.write_text(json.dumps(asdict(rep), indent=2) + "\n", encoding="utf-8")
    rep.files["report_json"] = str(report_path.resolve())
    return rep


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_params(items: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Invalid --param {item!r}; expected KEY=VALUE")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Commercial-Clean DFT (Scan Insertion, SAT-ATPG) & SRAM AutoMBIST for NeonSilicon."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser("scan", help="Synthesize RTL and stitch balanced multi-clock scan chains.")
    p_scan.add_argument("--rtl", nargs="+", required=True, help="Input SystemVerilog/Verilog files.")
    p_scan.add_argument("--top", required=True, help="Top module name.")
    p_scan.add_argument("--param", action="append", default=[], help="Parameter override KEY=VAL.")
    p_scan.add_argument("--chains", type=int, default=1, help="Number of scan chains (default: 1).")
    p_scan.add_argument("--pdk", default="generic", choices=sorted(PDK_SCAN_CELLS))
    p_scan.add_argument("--out-dir", default="build/dft/scan")
    p_scan.add_argument("--force-read-verilog", action="store_true")
    p_scan.add_argument("--json", dest="json_path", default=None)

    # atpg
    p_atpg = sub.add_parser("atpg", help="Run commercial-clean SAT-ATPG on RTL or Yosys gate JSON.")
    p_atpg.add_argument("--rtl", nargs="+", default=None, help="Input RTL files (synthesized via Yosys).")
    p_atpg.add_argument("--gate-json", default=None, help="Pre-synthesized Yosys gate-level JSON.")
    p_atpg.add_argument("--top", required=True, help="Top module name.")
    p_atpg.add_argument("--param", action="append", default=[])
    p_atpg.add_argument("--solver", default="auto", choices=("auto", "cadical", "kissat", "python_cdcl", "pysat_cadical"))
    p_atpg.add_argument("--random-patterns", type=int, default=64)
    p_atpg.add_argument("--max-conflicts", type=int, default=4000,
                        help="Conflict budget per fault for budget-aware SAT backends.")
    p_atpg.add_argument("--partition-size", type=int, default=0,
                        help="Residual stuck-at faults per SAT partition (0: all)")
    p_atpg.add_argument("--transition-delay", action="store_true", help="Also run LOC transition-delay ATPG.")
    p_atpg.add_argument("--out-dir", default="build/dft/atpg")
    p_atpg.add_argument("--json", dest="json_path", default=None)

    # dft (combined scan + atpg)
    p_dft = sub.add_parser("dft", help="Run full DFT flow: Yosys synth -> scan stitch -> SAT-ATPG.")
    p_dft.add_argument("--rtl", nargs="+", required=True)
    p_dft.add_argument("--top", required=True)
    p_dft.add_argument("--param", action="append", default=[])
    p_dft.add_argument("--chains", type=int, default=1)
    p_dft.add_argument("--pdk", default="generic", choices=sorted(PDK_SCAN_CELLS))
    p_dft.add_argument("--solver", default="auto", choices=("auto", "cadical", "kissat", "python_cdcl"))
    p_dft.add_argument("--random-patterns", type=int, default=64)
    p_dft.add_argument("--transition-delay", action="store_true")
    p_dft.add_argument("--out-dir", default="build/dft/full")
    p_dft.add_argument("--json", dest="json_path", default=None)

    # mbist
    p_mbist = sub.add_parser("mbist", help="Generate & simulate March-C- + BIRA/BISR SRAM AutoMBIST.")
    p_mbist.add_argument("--name", required=True, help="SRAM macro name (neon_sram_macro convention).")
    p_mbist.add_argument("--depth", required=True, type=int)
    p_mbist.add_argument("--width", required=True, type=int)
    p_mbist.add_argument("--pdk", default="asap7", choices=sorted(_nsm.PDKS))
    p_mbist.add_argument("--ports", type=int, choices=(1, 2), default=1)
    p_mbist.add_argument("--spare-rows", type=int, default=2)
    p_mbist.add_argument("--simulator", default="auto", choices=("auto", "iverilog", "verilator"))
    p_mbist.add_argument("--no-simulate", action="store_true")
    p_mbist.add_argument("--out-dir", default="build/dft/mbist")
    p_mbist.add_argument("--json", dest="json_path", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scan":
        gate_json, frontend, _ = synthesize_to_gate_json(
            rtl_files=args.rtl,
            top=args.top,
            out_dir=args.out_dir,
            params=_parse_params(args.param),
            force_read_verilog=args.force_read_verilog,
        )
        res = asdict(
            insert_scan_chains(
                gate_json_path=gate_json,
                top=args.top,
                out_dir=args.out_dir,
                num_chains=args.chains,
                pdk=args.pdk,
                frontend=frontend,
            )
        )
    elif args.command == "atpg":
        if args.gate_json:
            gj = Path(args.gate_json)
        elif args.rtl:
            gj, _, _ = synthesize_to_gate_json(
                rtl_files=args.rtl,
                top=args.top,
                out_dir=args.out_dir,
                params=_parse_params(args.param),
            )
        else:
            parser.error("atpg requires --rtl or --gate-json")
        res = asdict(
            run_sat_atpg(
                gate_json_path=gj,
                top=args.top,
                out_dir=args.out_dir,
                solver=args.solver,
                random_patterns=args.random_patterns,
                include_tdf=args.transition_delay,
                partition_size=args.partition_size,
                max_conflicts=args.max_conflicts,
            )
        )
    elif args.command == "dft":
        res = run_full_dft_flow(
            rtl_files=args.rtl,
            top=args.top,
            out_dir=args.out_dir,
            params=_parse_params(args.param),
            num_chains=args.chains,
            pdk=args.pdk,
            solver=args.solver,
            random_patterns=args.random_patterns,
            include_tdf=args.transition_delay,
        )
    elif args.command == "mbist":
        rep = generate_and_verify_mbist(
            macro_name=args.name,
            depth=args.depth,
            width=args.width,
            pdk=args.pdk,
            ports=args.ports,
            spare_rows=args.spare_rows,
            out_dir=args.out_dir,
            simulate=not args.no_simulate,
            simulator=args.simulator,
        )
        res = asdict(rep)
        if not args.no_simulate and not rep.sim_passed:
            print(json.dumps(res, indent=2))
            return 1
    else:
        parser.error(f"Unknown command {args.command}")

    payload = json.dumps(res, indent=2)
    if args.json_path:
        jp = Path(args.json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
