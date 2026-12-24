#!/usr/bin/env python3
"""Automated Integrated Clock Gating (ICG) insertion & Yosys LEC pass for NeonSilicon.

Analyzes SystemVerilog RTL via Yosys (``read_slang`` with ``read_verilog -sv``
fallback) to discover enabled register banks (``$dffe``, ``$adffe``, ``$sdffe``,
``$sdffce``) of width >= ``min_width`` (default 8 bits), inserts PDK ICG cells
(default ``sky130_fd_sc_hd__dlclkp_1``), measures real post-synthesis cell/area
impact with Yosys + ABC + ``stat -liberty``, and formally verifies functional
equivalence using Yosys ``clk2fflogic`` + ``equiv_make`` + ``equiv_simple`` +
``equiv_induct`` + ``equiv_status -assert``.

Rule of Iron:
- ``measurement_kind = "post_synth_extracted"`` when backed by real Yosys
  netlist synthesis/transformation and ``stat -liberty`` (or Yosys structural
  extraction + formal LEC).
- ``measurement_kind = "analytical_proxy"`` when running the static RTL regex
  analyzer without Yosys.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

try:
    from tools import neon_synth_opt as _nso
except ImportError:
    import neon_synth_opt as _nso  # type: ignore[no-redef]


DEFAULT_ICG_CELLS: dict[str, dict[str, str]] = {
    "sky130": {
        "cell": "sky130_fd_sc_hd__dlclkp_1",
        "clk": "CLK",
        "gate": "GATE",
        "gclk": "GCLK",
    },
    "gf180": {
        "cell": "gf180mcu_fd_sc_mcu7t5v0__icgtp_1",
        "clk": "CLK",
        "gate": "E",
        "gclk": "Q",
    },
    "asap7": {
        "cell": "ICGx1_ASAP7_75t_R",
        "clk": "CLK",
        "gate": "ENA",
        "gclk": "GCLK",
    },
}

_ENABLED_FF_TYPES = frozenset({"$dffe", "$adffe", "$sdffe", "$sdffce"})
_ALL_FF_TYPES = frozenset({
    "$dff", "$dffe", "$adff", "$adffe", "$sdff", "$sdffe", "$sdffce", "$dffsre",
})


@dataclass(frozen=True)
class RegisterBank:
    bank_id: str
    cell_type: str
    width_bits: int
    cell_count: int
    clk_signal: str
    en_signal: str
    en_polarity: int
    srst_signal: str = ""
    srst_polarity: int = 1
    eligible: bool = False
    icg_instance: str = ""
    icg_cell: str = ""


@dataclass
class ClockGateReport:
    top_module: str
    pdk: str
    icg_cell: str
    min_width: int
    measurement_kind: str
    frontend: str = ""
    liberty: str = ""
    total_ff_bits: int = 0
    enabled_ff_bits: int = 0
    gated_ff_bits: int = 0
    gated_ff_pct: float = 0.0
    icg_cells_inserted: int = 0
    banks: list[RegisterBank] = field(default_factory=list)
    baseline_cells: int = 0
    baseline_area_um2: float = 0.0
    post_icg_cells: int = 0
    post_icg_area_um2: float = 0.0
    area_delta_um2: float = 0.0
    clock_power_savings_est_pct: float = 0.0
    clock_power_savings_note: str = (
        "Analytical dynamic clock-tree power estimate assuming 30% mean enable activity; "
        "cell counts and chip area are real post-synthesis Yosys+Liberty measurements."
    )
    lec_status: str = "not_run"
    lec_proven_equiv: int = 0
    lec_unproven_equiv: int = 0
    transformed_verilog: str = ""
    lec_script: str = ""


def _param_int(val: Any, default: int = 1) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s and set(s) <= {"0", "1"}:
            return int(s, 2)
        try:
            return int(s, 0)
        except ValueError:
            return default
    return default


def _build_net_name_map(module_json: dict[str, Any]) -> dict[int, str]:
    """Map Yosys JSON integer net IDs to readable signal names."""
    net_map: dict[int, str] = {}
    for name, info in (module_json.get("netnames") or {}).items():
        bits = info.get("bits") or []
        for idx, bit in enumerate(bits):
            if isinstance(bit, int) and bit not in net_map:
                net_map[bit] = name if len(bits) == 1 else f"{name}[{idx}]"
    return net_map


def _max_net_id(module_json: dict[str, Any]) -> int:
    max_id = 1
    for info in (module_json.get("ports") or {}).values():
        for b in info.get("bits") or []:
            if isinstance(b, int) and b > max_id:
                max_id = b
    for info in (module_json.get("netnames") or {}).values():
        for b in info.get("bits") or []:
            if isinstance(b, int) and b > max_id:
                max_id = b
    for cell in (module_json.get("cells") or {}).values():
        for bits in (cell.get("connections") or {}).values():
            for b in bits:
                if isinstance(b, int) and b > max_id:
                    max_id = b
    return max_id


def _icg_behavioral_verilog(
    icg_cell: str,
    clk_pin: str = "CLK",
    gate_pin: str = "GATE",
    gclk_pin: str = "GCLK",
) -> str:
    """Emit a standard active-low-latch + AND behavioral model for Yosys LEC."""
    return (
        f"module {icg_cell} (\n"
        f"    input  wire {clk_pin},\n"
        f"    input  wire {gate_pin},\n"
        f"    output wire {gclk_pin}\n"
        f");\n"
        f"    reg en_lat;\n"
        f"    always @* begin\n"
        f"        if (!{clk_pin}) en_lat <= {gate_pin};\n"
        f"    end\n"
        f"    assign {gclk_pin} = {clk_pin} & en_lat;\n"
        f"endmodule\n"
    )


def _icg_blackbox_verilog(
    icg_cell: str,
    clk_pin: str = "CLK",
    gate_pin: str = "GATE",
    gclk_pin: str = "GCLK",
) -> str:
    return (
        f"(* blackbox *)\n"
        f"module {icg_cell} (\n"
        f"    input  wire {clk_pin},\n"
        f"    input  wire {gate_pin},\n"
        f"    output wire {gclk_pin}\n"
        f");\n"
        f"endmodule\n"
    )


def transform_yosys_json_icg(
    yosys_json: dict[str, Any],
    top_module: str,
    min_width: int = 8,
    icg_cell: str = "sky130_fd_sc_hd__dlclkp_1",
    clk_pin: str = "CLK",
    gate_pin: str = "GATE",
    gclk_pin: str = "GCLK",
) -> tuple[dict[str, Any], list[RegisterBank], int, int, int]:
    """Insert ICG cells into a Yosys JSON netlist for >= ``min_width`` enabled banks.

    Returns ``(transformed_json, banks, total_ff_bits, enabled_ff_bits, gated_ff_bits)``.
    """
    data = json.loads(json.dumps(yosys_json))
    modules = data.get("modules") or {}
    if top_module not in modules:
        raise KeyError(f"Top module {top_module!r} not found in Yosys JSON")

    mod = modules[top_module]
    cells: dict[str, Any] = mod.get("cells") or {}
    netnames: dict[str, Any] = mod.setdefault("netnames", {})
    net_map = _build_net_name_map(mod)

    total_ff_bits = 0
    enabled_ff_bits = 0

    # Group posedge enabled FFs by (clk, en, en_pol, srst_or_none, srst_pol_or_none)
    # Note: $sdffe requires GATE = en_active | srst_active because sync reset
    # overrides enable; $dffe / $adffe / $sdffce only depend on en_active.
    groups: dict[tuple[Any, ...], list[str]] = {}
    for cname, cell in cells.items():
        ctype = cell.get("type", "")
        if ctype not in _ALL_FF_TYPES:
            continue
        params = cell.get("parameters") or {}
        width = _param_int(params.get("WIDTH", 1), 1)
        total_ff_bits += width

        if ctype not in _ENABLED_FF_TYPES:
            continue
        enabled_ff_bits += width

        clk_pol = _param_int(params.get("CLK_POLARITY", 1), 1)
        if clk_pol != 1:
            continue  # Standard dlclkp ICG gates posedge clocks only.

        conns = cell.get("connections") or {}
        clk_bits = conns.get("CLK") or []
        en_bits = conns.get("EN") or []
        if len(clk_bits) != 1 or len(en_bits) != 1:
            continue
        clk_bit = clk_bits[0]
        en_bit = en_bits[0]
        if not isinstance(clk_bit, int) or not isinstance(en_bit, int):
            continue
        en_pol = _param_int(params.get("EN_POLARITY", 1), 1)

        srst_bit: int | None = None
        srst_pol: int | None = None
        if ctype == "$sdffe":
            srst_bits = conns.get("SRST") or []
            if len(srst_bits) == 1 and isinstance(srst_bits[0], int):
                srst_bit = srst_bits[0]
                srst_pol = _param_int(params.get("SRST_POLARITY", 1), 1)

        key = (clk_bit, en_bit, en_pol, srst_bit, srst_pol)
        groups.setdefault(key, []).append(cname)

    next_net = _max_net_id(mod) + 1
    banks: list[RegisterBank] = []
    gated_ff_bits = 0
    icg_idx = 0

    for b_idx, (key, cell_names) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
        clk_bit, en_bit, en_pol, srst_bit, srst_pol = key
        width_sum = sum(
            _param_int((cells[cn].get("parameters") or {}).get("WIDTH", 1), 1)
            for cn in cell_names
        )
        ctypes = sorted({cells[cn].get("type", "") for cn in cell_names})
        eligible = width_sum >= min_width
        icg_inst_name = ""

        if eligible:
            icg_inst_name = f"u_neon_icg_{icg_idx}"
            icg_idx += 1
            gated_ff_bits += width_sum

            # Build active-high enable signal
            en_active = en_bit
            if en_pol == 0:
                en_active = next_net
                next_net += 1
                netnames[f"_neon_icg_en_act_{b_idx}"] = {"hide_name": 1, "bits": [en_active]}
                cells[f"$neon_icg_not_en_{b_idx}"] = {
                    "hide_name": 1,
                    "type": "$not",
                    "parameters": {"A_SIGNED": 0, "A_WIDTH": 1, "Y_WIDTH": 1},
                    "attributes": {},
                    "port_directions": {"A": "input", "Y": "output"},
                    "connections": {"A": [en_bit], "Y": [en_active]},
                }

            gate_sig = en_active
            if srst_bit is not None:
                srst_active = srst_bit
                if srst_pol == 0:
                    srst_active = next_net
                    next_net += 1
                    netnames[f"_neon_icg_srst_act_{b_idx}"] = {
                        "hide_name": 1,
                        "bits": [srst_active],
                    }
                    cells[f"$neon_icg_not_srst_{b_idx}"] = {
                        "hide_name": 1,
                        "type": "$not",
                        "parameters": {"A_SIGNED": 0, "A_WIDTH": 1, "Y_WIDTH": 1},
                        "attributes": {},
                        "port_directions": {"A": "input", "Y": "output"},
                        "connections": {"A": [srst_bit], "Y": [srst_active]},
                    }
                gate_sig = next_net
                next_net += 1
                netnames[f"_neon_icg_gate_{b_idx}"] = {"hide_name": 1, "bits": [gate_sig]}
                cells[f"$neon_icg_or_gate_{b_idx}"] = {
                    "hide_name": 1,
                    "type": "$or",
                    "parameters": {
                        "A_SIGNED": 0,
                        "B_SIGNED": 0,
                        "A_WIDTH": 1,
                        "B_WIDTH": 1,
                        "Y_WIDTH": 1,
                    },
                    "attributes": {},
                    "port_directions": {"A": "input", "B": "input", "Y": "output"},
                    "connections": {"A": [en_active], "B": [srst_active], "Y": [gate_sig]},
                }

            gclk_net = next_net
            next_net += 1
            gclk_name = f"neon_gclk_{b_idx}"
            netnames[gclk_name] = {"hide_name": 0, "bits": [gclk_net]}

            cells[icg_inst_name] = {
                "hide_name": 0,
                "type": icg_cell,
                "parameters": {},
                "attributes": {"neon_icg": 1},
                "port_directions": {
                    clk_pin: "input",
                    gate_pin: "input",
                    gclk_pin: "output",
                },
                "connections": {
                    clk_pin: [clk_bit],
                    gate_pin: [gate_sig],
                    gclk_pin: [gclk_net],
                },
            }

            # Convert bank's enabled FFs into non-enabled FFs clocked by gclk_net
            for cn in cell_names:
                c = cells[cn]
                ctype = c["type"]
                if ctype == "$dffe":
                    c["type"] = "$dff"
                elif ctype == "$adffe":
                    c["type"] = "$adff"
                elif ctype in ("$sdffe", "$sdffce"):
                    c["type"] = "$sdff"
                c.get("parameters", {}).pop("EN_POLARITY", None)
                c.get("port_directions", {}).pop("EN", None)
                c.get("connections", {}).pop("EN", None)
                c["connections"]["CLK"] = [gclk_net]

        banks.append(
            RegisterBank(
                bank_id=f"bank_{b_idx}",
                cell_type="+".join(ctypes),
                width_bits=width_sum,
                cell_count=len(cell_names),
                clk_signal=net_map.get(clk_bit, f"net_{clk_bit}"),
                en_signal=net_map.get(en_bit, f"net_{en_bit}"),
                en_polarity=en_pol,
                srst_signal=net_map.get(srst_bit, "") if srst_bit is not None else "",
                srst_polarity=srst_pol if srst_pol is not None else 1,
                eligible=eligible,
                icg_instance=icg_inst_name,
                icg_cell=icg_cell if eligible else "",
            )
        )

    return data, banks, total_ff_bits, enabled_ff_bits, gated_ff_bits


def analyze_rtl_icg_candidates(
    rtl_files: Sequence[str],
    min_width: int = 8,
    pdk: str = "sky130",
    icg_cell: str = "",
) -> ClockGateReport:
    """Static RTL regex fallback when Yosys is unavailable (``analytical_proxy``)."""
    cfg = DEFAULT_ICG_CELLS.get(pdk.lower(), DEFAULT_ICG_CELLS["sky130"])
    cell_name = icg_cell or cfg["cell"]
    widths: dict[str, int] = {}
    banks: list[RegisterBank] = []
    total_bits = 0
    gated_bits = 0
    icg_count = 0

    for fpath in rtl_files:
        text = Path(fpath).read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"\b(?:logic|reg)\s+(?:signed\s+)?\[(\d+)\s*:\s*(\d+)\]\s+(\w+)", text):
            hi, lo, name = int(m.group(1)), int(m.group(2)), m.group(3)
            widths[name] = abs(hi - lo) + 1

        for idx, m in enumerate(
            re.finditer(
                r"always_ff\s*@\s*\(\s*posedge\s+(\w+)[^)]*\)(.*?)end",
                text,
                flags=re.DOTALL,
            )
        ):
            clk_name = m.group(1)
            body = m.group(2)
            en_match = re.search(r"if\s*\(\s*(!?\w+)\s*\)\s*(?:begin)?([^;]+<=)", body)
            if not en_match:
                continue
            en_sig = en_match.group(1)
            assigned = re.findall(r"(\w+)\s*<=", body)
            w_sum = sum(widths.get(sig, 1) for sig in set(assigned))
            total_bits += w_sum
            elig = w_sum >= min_width
            if elig:
                gated_bits += w_sum
                icg_count += 1
            banks.append(
                RegisterBank(
                    bank_id=f"rtl_bank_{idx}",
                    cell_type="always_ff_en",
                    width_bits=w_sum,
                    cell_count=len(set(assigned)),
                    clk_signal=clk_name,
                    en_signal=en_sig,
                    en_polarity=0 if en_sig.startswith("!") else 1,
                    eligible=elig,
                    icg_instance=f"u_neon_icg_{idx}" if elig else "",
                    icg_cell=cell_name if elig else "",
                )
            )

    gated_pct = round(100.0 * gated_bits / total_bits, 2) if total_bits > 0 else 0.0
    savings_pct = round(max(0.0, gated_pct * 0.70 - icg_count * 0.5), 2) if gated_bits > 0 else 0.0
    return ClockGateReport(
        top_module=Path(rtl_files[0]).stem if rtl_files else "unknown",
        pdk=pdk,
        icg_cell=cell_name,
        min_width=min_width,
        measurement_kind="analytical_proxy",
        frontend="static_regex",
        total_ff_bits=total_bits,
        enabled_ff_bits=total_bits,
        gated_ff_bits=gated_bits,
        gated_ff_pct=gated_pct,
        icg_cells_inserted=icg_count,
        banks=banks,
        clock_power_savings_est_pct=savings_pct,
        lec_status="skipped_no_yosys",
    )


def _run_yosys_stat_liberty(
    yosys_cmd: str,
    prefix: Sequence[str],
    timeout_s: int = 180,
) -> tuple[bool, int, float, str]:
    proc = subprocess.run(
        ["yosys", *prefix, "-p", yosys_cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        return False, 0, 0.0, combined
    _, area_um2, cells = _nso.parse_yosys_abc_output(combined)
    return True, cells, round(area_um2, 4), combined


def run_clock_gating(
    rtl_files: Sequence[str],
    top_module: str,
    pdk: str = "sky130",
    liberty: str = "",
    min_width: int = 8,
    icg_cell: str = "",
    clk_pin: str = "",
    gate_pin: str = "",
    gclk_pin: str = "",
    use_slang: bool = True,
    params: Mapping[str, Any] | None = None,
    lower_memories: bool = False,
    out_dir: str | Path | None = None,
    run_lec: bool = True,
    mean_activity: float = 0.30,
    timeout_s: int = 180,
) -> ClockGateReport:
    """Run real Yosys ICG detection, insertion, Liberty stat, and formal LEC."""
    cfg = DEFAULT_ICG_CELLS.get(pdk.lower(), DEFAULT_ICG_CELLS["sky130"])
    icg_name = icg_cell or cfg["cell"]
    c_pin = clk_pin or cfg["clk"]
    g_pin = gate_pin or cfg["gate"]
    o_pin = gclk_pin or cfg["gclk"]

    if shutil.which("yosys") is None:
        return analyze_rtl_icg_candidates(
            rtl_files=rtl_files, min_width=min_width, pdk=pdk, icg_cell=icg_name
        )

    lib_path = liberty or _nso.find_liberty(pdk)
    persist_dir = Path(out_dir) if out_dir else None
    if persist_dir is not None:
        persist_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="neon_icg_") as tmp:
        work = persist_dir if persist_dir is not None else Path(tmp)
        orig_json_path = work / f"{top_module}_pre_icg.json"
        orig_v_path = work / f"{top_module}_pre_icg.v"
        icg_json_path = work / f"{top_module}_icg.json"
        icg_v_path = work / f"{top_module}_icg.v"
        icg_bb_path = work / f"{icg_name}_bb.v"
        icg_beh_path = work / f"{icg_name}_beh.v"
        lec_ys_path = work / f"{top_module}_icg_lec.ys"

        icg_bb_path.write_text(
            _icg_blackbox_verilog(icg_name, c_pin, g_pin, o_pin), encoding="utf-8"
        )
        icg_beh_path.write_text(
            _icg_behavioral_verilog(icg_name, c_pin, g_pin, o_pin), encoding="utf-8"
        )

        # 1. Elaborate RTL with Yosys preserving $dffe/$adffe/$sdffe cells
        mem_pass = "memory_map" if lower_memories else "memory -nomap"
        frontend_used = ""
        elab_ok = False
        candidates = [True, False] if use_slang else [False]
        for slang_try in candidates:
            prefix, read_cmd = _nso._build_read_commands(
                rtl_files, top_module, slang_try, params=params
            )
            yosys_cmd = (
                f"{read_cmd}; "
                f"hierarchy -check -top {top_module}; "
                f"proc; flatten; opt; {mem_pass}; opt; opt_dff; "
                f'write_json "{orig_json_path.as_posix()}"; '
                f'write_verilog -noattr "{orig_v_path.as_posix()}"'
            )
            proc = subprocess.run(
                ["yosys", *prefix, "-p", yosys_cmd],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0 and orig_json_path.exists():
                frontend_used = "read_slang" if slang_try else "read_verilog_sv"
                elab_ok = True
                break

        if not elab_ok:
            raise RuntimeError(f"Yosys elaboration failed for {top_module}")

        # 2. Detect eligible >= min_width enabled banks & insert ICG cells
        raw_json = json.loads(orig_json_path.read_text(encoding="utf-8"))
        icg_json, banks, total_ff, en_ff, gated_ff = transform_yosys_json_icg(
            raw_json,
            top_module=top_module,
            min_width=min_width,
            icg_cell=icg_name,
            clk_pin=c_pin,
            gate_pin=g_pin,
            gclk_pin=o_pin,
        )
        icg_json_path.write_text(json.dumps(icg_json, indent=2), encoding="utf-8")

        # 3. Emit clean transformed Verilog via Yosys read_json
        emit_cmd = (
            f'read_verilog "{icg_bb_path.as_posix()}"; '
            f'read_json "{icg_json_path.as_posix()}"; '
            f"opt_clean; "
            f'write_verilog -noattr "{icg_v_path.as_posix()}"'
        )
        proc_emit = subprocess.run(
            ["yosys", "-p", emit_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc_emit.returncode != 0:
            raise RuntimeError(f"Yosys ICG Verilog emit failed: {proc_emit.stderr[-300:]}")

        # 4. Real post-synthesis cell count & chip area (baseline vs post-ICG)
        base_cells, base_area = 0, 0.0
        icg_cells, icg_area = 0, 0.0
        if lib_path and Path(lib_path).exists():
            lib_posix = Path(lib_path).as_posix()

            def mapped_output(variant: str) -> str:
                if persist_dir is None:
                    return ""
                netlist = work / f"{top_module}_{variant}_mapped.v"
                return f'; write_verilog -noattr -noexpr "{netlist.as_posix()}"'

            # Avoid collisions between imported JSON auto IDs and new techmap cells.
            base_cmd = (
                f'read_json "{orig_json_path.as_posix()}"; '
                f"rename -enumerate; synth -top {top_module} -noabc; "
                f'dfflibmap -liberty "{lib_posix}"; '
                f'abc -liberty "{lib_posix}"; opt_clean; '
                f'stat -liberty "{lib_posix}"' + mapped_output("pre_icg")
            )
            ok_b, base_cells, base_area, base_log = _run_yosys_stat_liberty(base_cmd, [], timeout_s)
            if not ok_b or base_area <= 0:
                raise RuntimeError(f"Baseline area mapping failed: {base_log[-800:]}")

            post_cmd = (
                f'read_verilog "{icg_bb_path.as_posix()}"; '
                f'read_json "{icg_json_path.as_posix()}"; '
                f"rename -enumerate; synth -top {top_module} -noabc; "
                f'dfflibmap -liberty "{lib_posix}"; '
                f'abc -liberty "{lib_posix}"; opt_clean; '
                f'stat -liberty "{lib_posix}"' + mapped_output("icg")
            )
            ok_p, icg_cells, icg_area, post_log = _run_yosys_stat_liberty(post_cmd, [], timeout_s)
            if not ok_p or icg_area <= 0:
                raise RuntimeError(f"Post-ICG area mapping failed: {post_log[-800:]}")

        # 5. Formal Equivalence Verification (Yosys clk2fflogic + equiv_make/induct)
        lec_status = "not_run"
        proven_cnt = 0
        unproven_cnt = 0
        lec_script_text = (
            f"# NeonSilicon ICG Formal Equivalence Script ({top_module})\n"
            f'read_verilog "{orig_v_path.as_posix()}"\n'
            f"rename {top_module} gold\n"
            f'read_verilog "{icg_beh_path.as_posix()}"\n'
            f'read_verilog "{icg_v_path.as_posix()}"\n'
            f"rename {top_module} gate\n"
            f"hierarchy\n"
            f"proc; flatten; opt; memory; opt; clk2fflogic\n"
            f"equiv_make gold gate equiv\n"
            f"equiv_simple -short -undef equiv\n"
            f"equiv_induct equiv\n"
            f"equiv_status -assert equiv\n"
        )
        lec_ys_path.write_text(lec_script_text, encoding="utf-8")

        if run_lec:
            proc_lec = subprocess.run(
                ["yosys", "-s", lec_ys_path.as_posix()],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            lec_out = proc_lec.stdout + "\n" + proc_lec.stderr
            m_eq = re.search(
                r"Of those cells\s+(\d+)\s+are proven and\s+(\d+)\s+are unproven",
                lec_out,
            )
            if m_eq:
                proven_cnt = int(m_eq.group(1))
                unproven_cnt = int(m_eq.group(2))
            if proc_lec.returncode == 0 and "Equivalence successfully proven!" in lec_out:
                lec_status = "PASS"
            else:
                # Fallback to bounded SAT miter if unbounded induction hits complex reset/mux loops
                miter_cmd = (
                    f'read_verilog "{orig_v_path.as_posix()}"; rename {top_module} gold; '
                    f'read_verilog "{icg_beh_path.as_posix()}"; '
                    f'read_verilog "{icg_v_path.as_posix()}"; rename {top_module} gate; '
                    f"hierarchy; proc; flatten; opt; memory; opt; clk2fflogic; "
                    f"miter -equiv -flatten -make_assert gold gate miter; "
                    f"sat -verify -prove-asserts -seq 4 -set-init-zero miter"
                )
                proc_sat = subprocess.run(
                    ["yosys", "-p", miter_cmd],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if proc_sat.returncode == 0 and "SAT proof finished - no model found: SUCCESS!" in (
                    proc_sat.stdout + proc_sat.stderr
                ):
                    lec_status = "PASS_BMC4"
                else:
                    lec_status = "FAIL"

        icg_inserted = sum(1 for b in banks if b.eligible)
        gated_pct = round(100.0 * gated_ff / total_ff, 2) if total_ff > 0 else 0.0
        # Analytical clock-tree dynamic power savings estimate:
        # Gated FFs save (1 - mean_activity) of their clock-pin switching, minus ~1.5 FF equiv per ICG.
        if total_ff > 0 and gated_ff > 0:
            eff_saved_bits = max(0.0, gated_ff * (1.0 - mean_activity) - icg_inserted * 1.5)
            savings_pct = round(100.0 * eff_saved_bits / total_ff, 2)
        else:
            savings_pct = 0.0

        return ClockGateReport(
            top_module=top_module,
            pdk=pdk,
            icg_cell=icg_name,
            min_width=min_width,
            measurement_kind="post_synth_extracted",
            frontend=frontend_used,
            liberty=lib_path,
            total_ff_bits=total_ff,
            enabled_ff_bits=en_ff,
            gated_ff_bits=gated_ff,
            gated_ff_pct=gated_pct,
            icg_cells_inserted=icg_inserted,
            banks=banks,
            baseline_cells=base_cells,
            baseline_area_um2=base_area,
            post_icg_cells=icg_cells,
            post_icg_area_um2=icg_area,
            area_delta_um2=round(icg_area - base_area, 4) if (base_area > 0 and icg_area > 0) else 0.0,
            clock_power_savings_est_pct=savings_pct,
            lec_status=lec_status,
            lec_proven_equiv=proven_cnt,
            lec_unproven_equiv=unproven_cnt,
            transformed_verilog=str(icg_v_path) if persist_dir is not None else "",
            lec_script=str(lec_ys_path) if persist_dir is not None else "",
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Automated ICG clock-gating insertion and Yosys formal LEC pass."
    )
    parser.add_argument("--top", required=True, help="Top module name")
    parser.add_argument("--rtl", nargs="+", required=True, help="SystemVerilog/Verilog RTL files")
    parser.add_argument("--pdk", default="sky130", choices=["sky130", "gf180", "asap7"])
    parser.add_argument("--liberty", default="", help="Liberty file path (auto-discovered if omitted)")
    parser.add_argument("--icg-cell", default="", help="Override PDK ICG cell name")
    parser.add_argument("--min-width", type=int, default=8, help="Minimum register bank width (default: 8)")
    parser.add_argument("--param", action="append", default=[], help="RTL parameter override PARAM=VALUE")
    parser.add_argument("--lower-memories", action="store_true", help="Lower memories to FFs before ICG scan")
    parser.add_argument("--no-slang", action="store_true", help="Force read_verilog -sv")
    parser.add_argument("--no-lec", action="store_true", help="Skip Yosys formal equivalence check")
    parser.add_argument("--out-dir", default="", help="Directory to write transformed netlist + LEC script")
    parser.add_argument("--output", default="", help="Optional JSON report path")
    args = parser.parse_args(argv)

    params = _nso._parse_params(args.param) if args.param else None
    report = run_clock_gating(
        rtl_files=args.rtl,
        top_module=args.top,
        pdk=args.pdk,
        liberty=args.liberty,
        min_width=args.min_width,
        icg_cell=args.icg_cell,
        use_slang=not args.no_slang,
        params=params,
        lower_memories=args.lower_memories,
        out_dir=args.out_dir or None,
        run_lec=not args.no_lec,
    )
    payload = asdict(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
