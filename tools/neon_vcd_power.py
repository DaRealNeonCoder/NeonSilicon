#!/usr/bin/env python3
"""VCD toggle-rate analyzer and OpenSTA activity-based power estimator.

Parses IEEE 1364 Value Change Dump (VCD) files from Verilator/Icarus/cocotb
simulations, computes per-signal and hierarchical toggle rates (transitions per
clock cycle), exports OpenSTA ``set_power_activity`` Tcl constraints, and
computes dynamic + leakage power and energy per token (``tok/s/W``, ``mJ/tok``).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence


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


_TIMESCALE_TO_PS = {
    "fs": 1e-3,
    "ps": 1.0,
    "ns": 1e3,
    "us": 1e6,
    "ms": 1e9,
    "s": 1e12,
}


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


def generate_opensta_activity_tcl(
    signals: dict[str, SignalActivity],
    cycles: float,
    max_nets: int = 200,
) -> str:
    """Emit OpenSTA ``set_power_activity`` commands for top toggling nets."""
    lines = ["# Auto-generated by tools/neon_vcd_power.py for OpenSTA"]
    ranked = sorted(
        signals.values(),
        key=lambda s: s.toggle_rate_per_cycle(cycles),
        reverse=True,
    )[:max_nets]
    for sig in ranked:
        act = min(2.0, sig.toggle_rate_per_cycle(cycles))
        duty = sig.duty_cycle if sig.width == 1 else 0.5
        lines.append(
            f"set_power_activity -pins [get_pins -quiet {sig.full_name}] "
            f"-activity {act:.6f} -duty {duty:.4f}"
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
    """Estimate dynamic/leakage power and tok/s/W from VCD toggle activity."""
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
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VCD toggle-rate & OpenSTA power estimator.")
    parser.add_argument("vcd", help="Input VCD file path")
    parser.add_argument("--clock-mhz", type=float, default=1000.0)
    parser.add_argument("--vdd", type=float, default=0.7)
    parser.add_argument("--cap-ff-per-bit", type=float, default=12.0)
    parser.add_argument("--leakage-mw", type=float, default=5.0)
    parser.add_argument("--tps", type=float, default=None, help="Measured tokens/sec")
    parser.add_argument("--emit-sta-tcl", default="", help="Optional OpenSTA activity Tcl output")
    parser.add_argument("--output", default="", help="Optional JSON report path")
    args = parser.parse_args(argv)

    vcd_text = Path(args.vcd).read_text(encoding="utf-8", errors="replace")
    report = estimate_vcd_power(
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
        tcl = generate_opensta_activity_tcl(sigs, report.cycles)
        Path(args.emit_sta_tcl).parent.mkdir(parents=True, exist_ok=True)
        Path(args.emit_sta_tcl).write_text(tcl)

    payload = asdict(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
