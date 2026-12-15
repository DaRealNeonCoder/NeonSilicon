#!/usr/bin/env python3
"""Perfetto / Chrome Trace Event exporter for neonSim and GPT-OSS-20B timelines.

Converts cycle-level execution phases (compute, multicast, KV SRAM, HBM DMA,
queue stalls) into Chrome Trace Event JSON (``traceEvents``) viewable directly
in https://ui.perfetto.dev or ``chrome://tracing``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class TraceSpan:
    name: str
    category: str
    pid: int
    tid: int
    start_cycle: int
    dur_cycles: int
    args: dict[str, Any] = field(default_factory=dict)


class PerfettoTraceBuilder:
    """Accumulates hardware timeline spans and counters for Perfetto export."""

    def __init__(self, clock_ghz: float = 1.5) -> None:
        self.clock_ghz = clock_ghz
        self._events: list[dict[str, Any]] = []

    def _cycles_to_us(self, cycles: int) -> float:
        # 1 cycle at 1.0 GHz = 1 ns = 0.001 us
        return round(cycles / (self.clock_ghz * 1000.0), 6)

    def set_process_name(self, pid: int, name: str) -> None:
        self._events.append(
            {"name": "process_name", "ph": "M", "pid": pid, "args": {"name": name}}
        )

    def set_thread_name(self, pid: int, tid: int, name: str) -> None:
        self._events.append(
            {"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": name}}
        )

    def add_span(self, span: TraceSpan) -> None:
        self._events.append(
            {
                "name": span.name,
                "cat": span.category,
                "ph": "X",
                "ts": self._cycles_to_us(span.start_cycle),
                "dur": self._cycles_to_us(max(1, span.dur_cycles)),
                "pid": span.pid,
                "tid": span.tid,
                "args": span.args,
            }
        )

    def add_counter(self, name: str, pid: int, cycle: int, values: dict[str, float]) -> None:
        self._events.append(
            {
                "name": name,
                "ph": "C",
                "ts": self._cycles_to_us(cycle),
                "pid": pid,
                "args": values,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "traceEvents": self._events,
            "displayTimeUnit": "ns",
            "otherData": {"clock_ghz": self.clock_ghz, "generator": "neon_perfetto.py"},
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")


def build_decode_step_trace(
    layers: int = 4,
    clusters: int = 4,
    clock_ghz: float = 1.5,
    attn_cycles: int = 180,
    moe_cycles: int = 240,
    multicast_cycles: int = 40,
    kv_stall_cycles: int = 25,
) -> dict[str, Any]:
    """Generate a synthetic multi-cluster NeonGrid decode-step Perfetto trace."""
    builder = PerfettoTraceBuilder(clock_ghz=clock_ghz)
    for c in range(clusters):
        pid = c + 1
        builder.set_process_name(pid, f"Cluster_{c}")
        builder.set_thread_name(pid, 1, "Attention_Engine")
        builder.set_thread_name(pid, 2, "MoE_MXDot_Array")
        builder.set_thread_name(pid, 3, "Multicast_KV_Bus")

        cycle = 0
        for layer in range(layers):
            # Attention + KV stall
            builder.add_span(
                TraceSpan(
                    name=f"L{layer}_Attn",
                    category="attention",
                    pid=pid,
                    tid=1,
                    start_cycle=cycle,
                    dur_cycles=attn_cycles,
                    args={"layer": layer, "cluster": c},
                )
            )
            if kv_stall_cycles > 0:
                builder.add_span(
                    TraceSpan(
                        name=f"L{layer}_KV_Stall",
                        category="stall",
                        pid=pid,
                        tid=3,
                        start_cycle=cycle + attn_cycles // 2,
                        dur_cycles=kv_stall_cycles,
                        args={"reason": "kv_bank_conflict"},
                    )
                )
            cycle += attn_cycles + kv_stall_cycles

            # Multicast weight broadcast
            builder.add_span(
                TraceSpan(
                    name=f"L{layer}_Multicast",
                    category="interconnect",
                    pid=pid,
                    tid=3,
                    start_cycle=cycle,
                    dur_cycles=multicast_cycles,
                )
            )
            cycle += multicast_cycles

            # MoE compute with slight per-cluster expert imbalance
            imbalance = (c * 15) % 45
            builder.add_span(
                TraceSpan(
                    name=f"L{layer}_MoE",
                    category="compute",
                    pid=pid,
                    tid=2,
                    start_cycle=cycle,
                    dur_cycles=moe_cycles + imbalance,
                    args={"imbalance_cycles": imbalance},
                )
            )
            builder.add_counter(
                "Active_Utilization",
                pid=pid,
                cycle=cycle,
                values={"util_pct": round(100.0 * moe_cycles / (moe_cycles + imbalance + kv_stall_cycles), 1)},
            )
            cycle += moe_cycles + imbalance

    return builder.to_dict()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export NeonGrid Perfetto/Chrome trace JSON.")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--clock-ghz", type=float, default=1.5)
    parser.add_argument("--output", required=True, help="Output Perfetto JSON path")
    args = parser.parse_args(argv)

    trace = build_decode_step_trace(
        layers=args.layers,
        clusters=args.clusters,
        clock_ghz=args.clock_ghz,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
