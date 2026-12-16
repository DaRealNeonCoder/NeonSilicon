#!/usr/bin/env python3
"""VCD toggle-rate analyzer and OpenSTA vector-driven power estimator (v2).

Provides two explicitly labeled measurement backends (Rule of Iron):
1. ``post_route_extracted`` (``--opensta`` / :func:`run_opensta_vcd_power`):
   Invokes OpenSTA's native ``read_vcd -scope <scope>`` (or ``read_saif``) on a
   post-route gate-level netlist (``.nl.v``) + extracted parasitics (``.spef``)
   + Liberty (``.lib``) + constraints (``.sdc``) and parses ``report_power``.
2. ``analytical_proxy`` (legacy default / :func:`estimate_vcd_power`):
   Parses IEEE 1364 VCD toggle rates and estimates dynamic power using the
   ``0.5 * alpha * C * V^2 * f`` ``cap_ff_per_bit`` heuristic. Strictly tagged
   with ``measurement_kind="analytical_proxy"`` and
   ``model_kind="analytical_vcd_proxy"``.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SignalActivity:
    id_code: str
    name: str
    scope: str
    width: int
    toggles: int = 0
    duty_high_time: int = 0
    total_time: int = 0

    @property
    def full_name(self) -> str:
        return f"{self.scope}.{self.name}" if self.scope else self.name

    @property
    def duty_cycle(self) -> float:
        return self.duty_high_time / self.total_time if self.total_time > 0 else 0.0

    def toggle_rate_per_cycle(self, cycles: float) -> float:
        if cycles <= 0 or self.width <= 0:
            return 0.0
        return self.toggles / (cycles * self.width)


@dataclass
class VcdPowerReport:
    """Analytical VCD toggle-rate power estimate (strictly a proxy)."""

    vcd_path: str
    timescale_ps: float
    duration_ps: float
    clock_mhz: float
    cycles: float
    signal_count: int
    total_bits: int
    mean_toggle_rate: float
    dynamic_power_mw: float
    leakage_power_mw: float
    total_power_mw: float
    tokens_per_sec: float | None = None
    tokens_per_sec_per_watt: float | None = None
    mj_per_token: float | None = None
    top_toggling: list[dict[str, object]] = field(default_factory=list)
    measurement_kind: str = "analytical_proxy"
    model_kind: str = "analytical_vcd_proxy"


@dataclass
class OpenStaPowerReport:
    """Real OpenSTA post-route vector-driven power measurement."""

    top_module: str
    vcd_path: str
    scope: str
    netlist_path: str
    spef_path: str
    liberty_paths: list[str]
    sdc_path: str
    activity_source: str
    internal_power_w: float
    switching_power_w: float
    leakage_power_w: float
    total_power_w: float
    internal_power_mw: float
    switching_power_mw: float
    leakage_power_mw: float
    total_power_mw: float
    groups: dict[str, dict[str, float]] = field(default_factory=dict)
    tokens_per_sec: float | None = None
    tokens_per_sec_per_watt: float | None = None
    mj_per_token: float | None = None
    sta_warnings: list[str] = field(default_factory=list)
    tcl_script_path: str = ""
    measurement_kind: str = "post_route_extracted"
    model_kind: str = "opensta_read_vcd"


_TIMESCALE_TO_PS = {
    "fs": 1e-3,
    "ps": 1.0,
    "ns": 1e3,
    "us": 1e6,
    "ms": 1e9,
    "s": 1e12,
}

_BUS_SLICE_RE = re.compile(r"\[\d+:\d+\]$")


def _parse_timescale_ps(token: str) -> float:
    token = token.strip().lower()
    for unit, mult in sorted(_TIMESCALE_TO_PS.items(), key=lambda kv: -len(kv[0])):
        if token.endswith(unit):
            num_str = token[: -len(unit)].strip()
            num = float(num_str) if num_str else 1.0
            return num * mult
    return 1.0


def _bit_diff(old: str, new: str, width: int) -> int:
    """Count bit transitions between two binary strings."""
    a = old.rjust(width, "0")[-width:]
    b = new.rjust(width, "0")[-width:]
    return sum(1 for x, y in zip(a, b) if x != y and x in "01" and y in "01")


def parse_vcd(vcd_text: str) -> tuple[float, int, dict[str, SignalActivity]]:
    """Parse VCD text and return (timescale_ps, end_time_ticks, signals_by_id)."""
    timescale_ps = 1.0
    scope_stack: list[str] = []
    signals: dict[str, SignalActivity] = {}
    last_val: dict[str, str] = {}
    last_time: dict[str, int] = {}

    cur_time = 0
    in_timescale = False
    in_header = True

    for raw_line in vcd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if in_header:
            if in_timescale:
                if "$end" in line:
                    tok = line.replace("$end", "").strip()
                    if tok:
                        timescale_ps = _parse_timescale_ps(tok)
                    in_timescale = False
                else:
                    timescale_ps = _parse_timescale_ps(line)
                continue

            if line.startswith("$timescale"):
                rest = line[len("$timescale"):].replace("$end", "").strip()
                if rest:
                    timescale_ps = _parse_timescale_ps(rest)
                else:
                    in_timescale = True
            elif line.startswith("$scope"):
                parts = line.split()
                if len(parts) >= 3:
                    scope_stack.append(parts[2])
            elif line.startswith("$upscope"):
                if scope_stack:
                    scope_stack.pop()
            elif line.startswith("$var"):
                parts = line.split()
                if len(parts) >= 5:
                    width = int(parts[2])
                    code = parts[3]
                    name = parts[4]
                    if code not in signals:
                        signals[code] = SignalActivity(
                            id_code=code,
                            name=name,
                            scope=".".join(scope_stack),
                            width=width,
                        )
            elif line.startswith("$enddefinitions"):
                in_header = False
            continue

        # Value change section
        if line.startswith("#"):
            try:
                cur_time = int(line[1:])
            except ValueError:
                pass
            continue
        if line.startswith("$"):
            continue

        if line[0] in "01xXzZ":
            val = line[0].lower()
            code = line[1:].strip()
            sig = signals.get(code)
            if sig is not None:
                prev = last_val.get(code)
                if prev is not None:
                    dt = max(0, cur_time - last_time.get(code, 0))
                    if prev == "1":
                        sig.duty_high_time += dt
                    if prev in "01" and val in "01" and prev != val:
                        sig.toggles += 1
                last_val[code] = val
                last_time[code] = cur_time
        elif line[0] in "bB":
            parts = line[1:].split()
            if len(parts) == 2:
                val, code = parts[0].lower(), parts[1]
                sig = signals.get(code)
                if sig is not None:
                    prev = last_val.get(code)
                    if prev is not None:
                        sig.toggles += _bit_diff(prev, val, sig.width)
                    last_val[code] = val
                    last_time[code] = cur_time

    for code, sig in signals.items():
        if code in last_val:
            dt = max(0, cur_time - last_time.get(code, 0))
            if sig.width == 1 and last_val[code] == "1":
                sig.duty_high_time += dt
        sig.total_time = cur_time

    return timescale_ps, cur_time, signals


def map_vcd_signal_to_net(
    sig: SignalActivity,
    strip_scope_prefix: str = "",
    hierarchy_sep: str = "/",
    net_map: Mapping[str, str] | None = None,
) -> str:
    """Map a VCD hierarchical signal name to a gate-level netlist net name.

    Converts dot-separated VCD hierarchy (e.g. ``tb.dut.u0.alu_out``) to
    OpenSTA netlist hierarchy (e.g. ``u0/alu_out`` when ``strip_scope_prefix="tb.dut"``)
    and strips trailing bus range annotations (``[7:0]``).
    """
    full = sig.full_name
    if net_map and full in net_map:
        return net_map[full]

    rel = full
    if strip_scope_prefix:
        prefix = strip_scope_prefix.rstrip(".") + "."
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
        elif rel == strip_scope_prefix.rstrip("."):
            rel = sig.name

    rel = _BUS_SLICE_RE.sub("", rel)
    if hierarchy_sep != ".":
        rel = rel.replace(".", hierarchy_sep)
    return rel


def generate_opensta_activity_tcl(
    signals: dict[str, SignalActivity],
    cycles: float,
    max_nets: int = 200,
    strip_scope_prefix: str = "",
    hierarchy_sep: str = "/",
    net_map: Mapping[str, str] | None = None,
) -> str:
    """Emit OpenSTA ``set_power_activity`` commands mapped via ``get_nets -quiet``.

    Unlike v1 (which emitted invalid dot-separated RTL paths directly to
    ``get_pins``), this resolves each mapped netlist net with
    ``get_nets -quiet``, then applies ``set_power_activity`` to the pins
    connected to that net (or matching top-level input ports).
    """
    lines = [
        "# Auto-generated by tools/neon_vcd_power.py (v2) for OpenSTA",
        "# Resolves VCD signals against netlist nets via get_nets -quiet.",
    ]
    ranked = sorted(
        signals.values(),
        key=lambda s: s.toggle_rate_per_cycle(cycles),
        reverse=True,
    )[:max_nets]

    for sig in ranked:
        act = min(2.0, sig.toggle_rate_per_cycle(cycles))
        duty = sig.duty_cycle if sig.width == 1 else 0.5
        net_base = map_vcd_signal_to_net(
            sig,
            strip_scope_prefix=strip_scope_prefix,
            hierarchy_sep=hierarchy_sep,
            net_map=net_map,
        )
        lines.append(f"# signal: {sig.full_name} -> net: {net_base}")
        if sig.width > 1:
            net_patterns = [f"{net_base}[{bit}]" for bit in range(sig.width)]
            # Also allow scalar/flat net name if synthesized without bus brackets
            net_patterns.append(net_base)
        else:
            net_patterns = [net_base]

        for net_pat in net_patterns:
            lines.append(
                f"set _nets [get_nets -quiet {{{net_pat}}}]\n"
                f"if {{[llength $_nets] > 0}} {{\n"
                f"  set _pins [get_pins -quiet -of_objects $_nets]\n"
                f"  if {{[llength $_pins] > 0}} {{\n"
                f"    set_power_activity -pins $_pins -activity {act:.6f} -duty {duty:.4f}\n"
                f"  }}\n"
                f"}}"
            )
    return "\n".join(lines) + "\n"


def estimate_vcd_power(
    vcd_text: str,
    vcd_path: str = "<memory>",
    clock_mhz: float = 1000.0,
    vdd_v: float = 0.7,
    cap_ff_per_bit: float = 12.0,
    leakage_power_mw: float = 5.0,
    tokens_per_sec: float | None = None,
) -> VcdPowerReport:
    """Estimate dynamic/leakage power from VCD toggles (analytical proxy).

    Tagged with ``measurement_kind="analytical_proxy"`` and
    ``model_kind="analytical_vcd_proxy"``. For extracted post-route power,
    use :func:`run_opensta_vcd_power`.
    """
    timescale_ps, end_ticks, signals = parse_vcd(vcd_text)
    duration_ps = end_ticks * timescale_ps
    period_ps = 1_000_000.0 / clock_mhz if clock_mhz > 0 else 1000.0
    cycles = max(1.0, duration_ps / period_ps) if duration_ps > 0 else 1.0

    total_bits = sum(s.width for s in signals.values())
    total_toggles = sum(s.toggles for s in signals.values())
    mean_tr = total_toggles / (cycles * total_bits) if total_bits > 0 else 0.0

    # P_dyn = 0.5 * alpha * C_total * V^2 * f
    c_total_f = total_bits * cap_ff_per_bit * 1e-15
    f_hz = clock_mhz * 1e6
    p_dyn_w = 0.5 * mean_tr * c_total_f * (vdd_v ** 2) * f_hz
    p_dyn_mw = p_dyn_w * 1e3
    p_tot_mw = p_dyn_mw + leakage_power_mw

    tps_per_w = None
    mj_per_tok = None
    if tokens_per_sec is not None and tokens_per_sec > 0 and p_tot_mw > 0:
        p_tot_w = p_tot_mw / 1000.0
        tps_per_w = round(tokens_per_sec / p_tot_w, 3)
        mj_per_tok = round(p_tot_mw / tokens_per_sec, 6)

    top_toggling = [
        {
            "signal": s.full_name,
            "width": s.width,
            "toggles": s.toggles,
            "toggle_rate": round(s.toggle_rate_per_cycle(cycles), 5),
        }
        for s in sorted(signals.values(), key=lambda x: x.toggles, reverse=True)[:10]
    ]

    return VcdPowerReport(
        vcd_path=vcd_path,
        timescale_ps=timescale_ps,
        duration_ps=round(duration_ps, 2),
        clock_mhz=clock_mhz,
        cycles=round(cycles, 2),
        signal_count=len(signals),
        total_bits=total_bits,
        mean_toggle_rate=round(mean_tr, 6),
        dynamic_power_mw=round(p_dyn_mw, 6),
        leakage_power_mw=round(leakage_power_mw, 6),
        total_power_mw=round(p_tot_mw, 6),
        tokens_per_sec=tokens_per_sec,
        tokens_per_sec_per_watt=tps_per_w,
        mj_per_token=mj_per_tok,
        top_toggling=top_toggling,
        measurement_kind="analytical_proxy",
        model_kind="analytical_vcd_proxy",
    )


_POWER_ROW_RE = re.compile(
    r"^(Sequential|Combinational|Clock|Macro|Pad|Total)\s+"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


def parse_opensta_power_report(stdout: str) -> dict[str, object]:
    """Parse OpenSTA ``report_power -digits 6`` table output.

    Returns dict with keys ``internal_w``, ``switching_w``, ``leakage_w``,
    ``total_w``, ``groups`` (per-group power in Watts), and ``warnings``.
    """
    groups: dict[str, dict[str, float]] = {}
    total: dict[str, float] | None = None
    warnings: list[str] = []

    for raw in stdout.splitlines():
        line = raw.strip()
        if line.startswith("Warning:"):
            warnings.append(line)
            continue
        m = _POWER_ROW_RE.match(line)
        if not m:
            continue
        grp = m.group(1)
        entry = {
            "internal_w": float(m.group(2)),
            "switching_w": float(m.group(3)),
            "leakage_w": float(m.group(4)),
            "total_w": float(m.group(5)),
        }
        if grp == "Total":
            total = entry
        else:
            groups[grp] = entry

    if total is None:
        raise ValueError("Could not parse OpenSTA 'Total' power row from report_power output.")

    return {
        "internal_w": total["internal_w"],
        "switching_w": total["switching_w"],
        "leakage_w": total["leakage_w"],
        "total_w": total["total_w"],
        "groups": groups,
        "warnings": warnings,
    }


def _resolve_sta_cmd(sta_cmd: Sequence[str] | None = None) -> list[str]:
    if sta_cmd:
        return list(sta_cmd)
    librelane_sh = REPO_ROOT / "asic" / "librelane.sh"
    if librelane_sh.exists():
        return [str(librelane_sh), "sta"]
    found = shutil.which("sta")
    if found:
        return [found]
    raise FileNotFoundError(
        "OpenSTA executable not found (checked asic/librelane.sh and PATH)."
    )


def build_opensta_vcd_power_tcl(
    top_module: str,
    netlist_path: str | Path,
    liberty_paths: Sequence[str | Path],
    spef_path: str | Path | None = None,
    sdc_path: str | Path | None = None,
    vcd_path: str | Path | None = None,
    saif_path: str | Path | None = None,
    scope: str = "",
    activity_tcl_path: str | Path | None = None,
    digits: int = 6,
) -> str:
    """Build an OpenSTA Tcl script for vector-driven post-route power analysis."""
    lines = ["# Auto-generated by tools/neon_vcd_power.py (v2) — OpenSTA read_vcd/read_saif power"]
    for lib in liberty_paths:
        lines.append(f"read_liberty {{{Path(lib).resolve()}}}")
    lines.append(f"read_verilog {{{Path(netlist_path).resolve()}}}")
    lines.append(f"link_design {top_module}")
    if spef_path:
        lines.append(f"read_spef {{{Path(spef_path).resolve()}}}")
    if sdc_path:
        lines.append(f"read_sdc {{{Path(sdc_path).resolve()}}}")

    if saif_path:
        scope_arg = f"-scope {{{scope}}} " if scope else ""
        lines.append(f"read_saif {scope_arg}{{{Path(saif_path).resolve()}}}")
    elif vcd_path:
        scope_arg = f"-scope {{{scope}}} " if scope else ""
        lines.append(f"read_vcd {scope_arg}{{{Path(vcd_path).resolve()}}}")
    elif activity_tcl_path:
        lines.append(f"source {{{Path(activity_tcl_path).resolve()}}}")

    lines.append(f"report_power -digits {digits}")
    return "\n".join(lines) + "\n"


def run_opensta_vcd_power(
    top_module: str,
    netlist_path: str | Path,
    liberty_paths: Sequence[str | Path],
    spef_path: str | Path | None = None,
    sdc_path: str | Path | None = None,
    vcd_path: str | Path | None = None,
    saif_path: str | Path | None = None,
    scope: str = "",
    activity_tcl_path: str | Path | None = None,
    tokens_per_sec: float | None = None,
    sta_cmd: Sequence[str] | None = None,
    workdir: str | Path | None = None,
    timeout_s: int = 180,
) -> OpenStaPowerReport:
    """Execute real OpenSTA ``read_vcd``/``read_saif`` + ``report_power``."""
    if not liberty_paths:
        raise ValueError("At least one Liberty (.lib) file is required for OpenSTA power analysis.")

    tcl_text = build_opensta_vcd_power_tcl(
        top_module=top_module,
        netlist_path=netlist_path,
        liberty_paths=liberty_paths,
        spef_path=spef_path,
        sdc_path=sdc_path,
        vcd_path=vcd_path,
        saif_path=saif_path,
        scope=scope,
        activity_tcl_path=activity_tcl_path,
    )

    if workdir is not None:
        out_dir = Path(workdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tcl_path = out_dir / f"{top_module}_vcd_power.tcl"
        tcl_path.write_text(tcl_text, encoding="utf-8")
        cleanup_dir = None
    else:
        cleanup_dir = tempfile.TemporaryDirectory(prefix="neon_vcd_sta_")
        tcl_path = Path(cleanup_dir.name) / f"{top_module}_vcd_power.tcl"
        tcl_path.write_text(tcl_text, encoding="utf-8")

    try:
        cmd = [*_resolve_sta_cmd(sta_cmd), "-no_splash", "-exit", str(tcl_path)]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            raise RuntimeError(
                f"OpenSTA exited with rc={proc.returncode} running {shlex.join(cmd)}:\n"
                f"{combined[-2000:]}"
            )
        parsed = parse_opensta_power_report(combined)
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()

    internal_w = float(parsed["internal_w"])
    switching_w = float(parsed["switching_w"])
    leakage_w = float(parsed["leakage_w"])
    total_w = float(parsed["total_w"])

    if saif_path:
        act_src = "saif"
        model_kind = "opensta_read_saif"
        src_path = str(saif_path)
    elif vcd_path:
        act_src = "vcd"
        model_kind = "opensta_read_vcd"
        src_path = str(vcd_path)
    elif activity_tcl_path:
        act_src = "activity_tcl"
        model_kind = "opensta_set_power_activity"
        src_path = str(activity_tcl_path)
    else:
        act_src = "default"
        model_kind = "opensta_default_activity"
        src_path = ""

    tps_per_w = None
    mj_per_tok = None
    if tokens_per_sec is not None and tokens_per_sec > 0 and total_w > 0:
        tps_per_w = round(tokens_per_sec / total_w, 3)
        mj_per_tok = round((total_w * 1e3) / tokens_per_sec, 6)

    return OpenStaPowerReport(
        top_module=top_module,
        vcd_path=src_path,
        scope=scope,
        netlist_path=str(netlist_path),
        spef_path=str(spef_path or ""),
        liberty_paths=[str(p) for p in liberty_paths],
        sdc_path=str(sdc_path or ""),
        activity_source=act_src,
        internal_power_w=internal_w,
        switching_power_w=switching_w,
        leakage_power_w=leakage_w,
        total_power_w=total_w,
        internal_power_mw=round(internal_w * 1e3, 6),
        switching_power_mw=round(switching_w * 1e3, 6),
        leakage_power_mw=round(leakage_w * 1e3, 6),
        total_power_mw=round(total_w * 1e3, 6),
        groups=parsed["groups"],  # type: ignore[arg-type]
        tokens_per_sec=tokens_per_sec,
        tokens_per_sec_per_watt=tps_per_w,
        mj_per_token=mj_per_tok,
        sta_warnings=parsed["warnings"],  # type: ignore[arg-type]
        tcl_script_path=str(tcl_path) if workdir is not None else "",
        measurement_kind="post_route_extracted",
        model_kind=model_kind,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="VCD toggle-rate & OpenSTA vector-driven power estimator (v2)."
    )
    parser.add_argument("vcd", nargs="?", default="", help="Input VCD file path")
    parser.add_argument("--clock-mhz", type=float, default=1000.0)
    parser.add_argument("--vdd", type=float, default=0.7)
    parser.add_argument("--cap-ff-per-bit", type=float, default=12.0)
    parser.add_argument("--leakage-mw", type=float, default=5.0)
    parser.add_argument("--tps", type=float, default=None, help="Measured tokens/sec")
    parser.add_argument("--emit-sta-tcl", default="", help="Optional OpenSTA activity Tcl output")
    parser.add_argument(
        "--strip-scope",
        default="",
        help="Hierarchy prefix to strip when mapping VCD signals to netlist nets",
    )
    parser.add_argument("--output", default="", help="Optional JSON report path")

    # OpenSTA post-route extracted backend
    parser.add_argument(
        "--opensta",
        action="store_true",
        help="Run real OpenSTA read_vcd/read_saif + report_power on post-route netlist",
    )
    parser.add_argument("--top", default="", help="Top module name (required with --opensta)")
    parser.add_argument("--netlist", default="", help="Post-route gate-level Verilog (.nl.v)")
    parser.add_argument("--spef", default="", help="Extracted parasitics (.spef)")
    parser.add_argument("--lib", action="append", default=[], help="Liberty (.lib) file (repeatable)")
    parser.add_argument("--sdc", default="", help="Timing constraints (.sdc)")
    parser.add_argument("--scope", default="", help="VCD/SAIF hierarchy scope for DUT")
    parser.add_argument("--saif", default="", help="Optional SAIF file instead of VCD")
    parser.add_argument("--workdir", default="", help="Working directory for OpenSTA scripts")
    parser.add_argument("--sta-cmd", default="", help="Override OpenSTA command (shell-split)")
    args = parser.parse_args(argv)

    if args.opensta:
        if not args.top or not args.netlist or not args.lib:
            parser.error("--opensta requires --top, --netlist, and at least one --lib")
        sta_cmd = shlex.split(args.sta_cmd) if args.sta_cmd else None
        report = run_opensta_vcd_power(
            top_module=args.top,
            netlist_path=args.netlist,
            liberty_paths=args.lib,
            spef_path=args.spef or None,
            sdc_path=args.sdc or None,
            vcd_path=args.vcd or None,
            saif_path=args.saif or None,
            scope=args.scope,
            tokens_per_sec=args.tps,
            sta_cmd=sta_cmd,
            workdir=args.workdir or None,
        )
        payload = asdict(report)
    else:
        if not args.vcd:
            parser.error("vcd positional argument is required unless --opensta is used")
        vcd_text = Path(args.vcd).read_text(encoding="utf-8", errors="replace")
        report_proxy = estimate_vcd_power(
            vcd_text,
            vcd_path=args.vcd,
            clock_mhz=args.clock_mhz,
            vdd_v=args.vdd,
            cap_ff_per_bit=args.cap_ff_per_bit,
            leakage_power_mw=args.leakage_mw,
            tokens_per_sec=args.tps,
        )
        if args.emit_sta_tcl:
            _, _, sigs = parse_vcd(vcd_text)
            tcl = generate_opensta_activity_tcl(
                sigs,
                report_proxy.cycles,
                strip_scope_prefix=args.strip_scope,
            )
            Path(args.emit_sta_tcl).parent.mkdir(parents=True, exist_ok=True)
            Path(args.emit_sta_tcl).write_text(tcl, encoding="utf-8")
        payload = asdict(report_proxy)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
