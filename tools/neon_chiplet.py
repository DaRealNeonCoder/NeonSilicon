#!/usr/bin/env python3
"""Multi-die chiplet, UCIe interconnect, and 2D thermal grid planner for NeonSilicon.

Models multi-die NeonGrid packages:
- UCIe 1.1/2.0 shoreline bandwidth, energy per bit (pJ/b), and hop latency
- 2D steady-state finite-difference thermal solver (HotSpot-compatible)
- Exports HotSpot ``.flp`` floorplan and ``.ptrace`` power trace files
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class UcieSpec:
    """UCIe package profile (Standard 2D organic vs Advanced 2.5D silicon interposer)."""
    name: str
    bw_gbps_per_mm: float   # Bidirectional GB/s per mm of die shoreline
    latency_ns: float       # Die-to-die link latency (ns)
    pj_per_bit: float       # Link energy (pJ/bit)


UCIE_PROFILES: dict[str, UcieSpec] = {
    "standard_2d": UcieSpec("standard_2d", bw_gbps_per_mm=160.0, latency_ns=2.0, pj_per_bit=0.50),
    "advanced_2p5d": UcieSpec("advanced_2p5d", bw_gbps_per_mm=1317.0, latency_ns=1.2, pj_per_bit=0.25),
}


@dataclass(frozen=True)
class ChipletDie:
    name: str
    row: int
    col: int
    width_mm: float
    height_mm: float
    power_w: float
    sram_gb: float = 0.0


@dataclass
class ChipletPackageReport:
    rows: int
    cols: int
    die_count: int
    ucie_profile: str
    total_area_mm2: float
    total_power_w: float
    total_sram_gb: float
    inter_die_bw_gbps: float
    max_hop_latency_ns: float
    ucie_power_w: float
    ambient_c: float
    peak_temp_c: float
    mean_temp_c: float
    thermal_throttled: bool
    temp_grid_c: list[list[float]] = field(default_factory=list)


def solve_thermal_grid_2d(
    power_grid_w: Sequence[Sequence[float]],
    die_w_mm: float,
    die_h_mm: float,
    ambient_c: float = 35.0,
    r_vertical_k_per_w: float = 0.35,
    r_lateral_k_per_w: float = 2.5,
    iterations: int = 200,
) -> list[list[float]]:
    """Solve 2D steady-state RC thermal network via Gauss-Seidel relaxation."""
    rows = len(power_grid_w)
    cols = len(power_grid_w[0]) if rows else 0
    if rows == 0 or cols == 0:
        return []

    g_vert = 1.0 / max(1e-6, r_vertical_k_per_w)
    g_lat = 1.0 / max(1e-6, r_lateral_k_per_w)
    temps = [[ambient_c for _ in range(cols)] for _ in range(rows)]

    for _ in range(iterations):
        max_delta = 0.0
        for r in range(rows):
            for c in range(cols):
                g_sum = g_vert
                rhs = power_grid_w[r][c] + g_vert * ambient_c
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        g_sum += g_lat
                        rhs += g_lat * temps[nr][nc]
                new_t = rhs / g_sum
                max_delta = max(max_delta, abs(new_t - temps[r][c]))
                temps[r][c] = new_t
        if max_delta < 1e-4:
            break

    return [[round(t, 2) for t in row] for row in temps]


def export_hotspot_files(
    chiplets: Sequence[ChipletDie],
    flp_path: Path,
    ptrace_path: Path,
) -> None:
    """Write HotSpot-compatible floorplan (.flp) and power trace (.ptrace) files."""
    flp_lines = ["# <unit-name>\t<width_m>\t<height_m>\t<left-x_m>\t<bottom-y_m>"]
    names: list[str] = []
    powers: list[str] = []
    for d in chiplets:
        w_m = d.width_mm * 1e-3
        h_m = d.height_mm * 1e-3
        x_m = d.col * w_m
        y_m = d.row * h_m
        flp_lines.append(f"{d.name}\t{w_m:.6f}\t{h_m:.6f}\t{x_m:.6f}\t{y_m:.6f}")
        names.append(d.name)
        powers.append(f"{d.power_w:.4f}")

    flp_path.parent.mkdir(parents=True, exist_ok=True)
    flp_path.write_text("\n".join(flp_lines) + "\n")
    ptrace_path.parent.mkdir(parents=True, exist_ok=True)
    ptrace_path.write_text("\t".join(names) + "\n" + "\t".join(powers) + "\n")


def plan_chiplet_package(
    rows: int = 2,
    cols: int = 2,
    die_width_mm: float = 20.0,
    die_height_mm: float = 20.0,
    die_power_w: float = 65.0,
    die_sram_gb: float = 4.5,
    ucie_profile: str = "advanced_2p5d",
    shoreline_frac: float = 0.6,
    ucie_utilization: float = 0.35,
    ambient_c: float = 35.0,
    max_tj_c: float = 95.0,
) -> ChipletPackageReport:
    """Analyze a rows x cols multi-die NeonGrid chiplet package."""
    spec = UCIE_PROFILES[ucie_profile]
    die_count = rows * cols
    total_area = die_count * die_width_mm * die_height_mm
    total_sram = die_count * die_sram_gb

    # Count adjacent die-to-die edges in the 2D mesh
    h_edges = rows * max(0, cols - 1)
    v_edges = max(0, rows - 1) * cols
    total_edges = h_edges + v_edges

    edge_len_mm = min(die_width_mm, die_height_mm) * shoreline_frac
    bw_per_edge_gbps = spec.bw_gbps_per_mm * edge_len_mm
    inter_die_bw = total_edges * bw_per_edge_gbps

    # Active UCIe link power: GB/s * 8 bits/B * pJ/bit = mW -> /1000 = W
    ucie_power_w = inter_die_bw * ucie_utilization * 8.0 * spec.pj_per_bit / 1000.0
    power_per_die = die_power_w + (ucie_power_w / max(1, die_count))
    power_grid = [[power_per_die for _ in range(cols)] for _ in range(rows)]

    temps = solve_thermal_grid_2d(
        power_grid,
        die_w_mm=die_width_mm,
        die_h_mm=die_height_mm,
        ambient_c=ambient_c,
    )
    flat_t = [t for row in temps for t in row]
    peak_t = max(flat_t) if flat_t else ambient_c
    mean_t = sum(flat_t) / len(flat_t) if flat_t else ambient_c

    max_hops = (rows - 1) + (cols - 1)
    max_hop_lat = max_hops * spec.latency_ns

    return ChipletPackageReport(
        rows=rows,
        cols=cols,
        die_count=die_count,
        ucie_profile=ucie_profile,
        total_area_mm2=round(total_area, 2),
        total_power_w=round(die_count * power_per_die, 2),
        total_sram_gb=round(total_sram, 3),
        inter_die_bw_gbps=round(inter_die_bw, 2),
        max_hop_latency_ns=round(max_hop_lat, 2),
        ucie_power_w=round(ucie_power_w, 3),
        ambient_c=ambient_c,
        peak_temp_c=round(peak_t, 2),
        mean_temp_c=round(mean_t, 2),
        thermal_throttled=peak_t > max_tj_c,
        temp_grid_c=temps,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NeonSilicon chiplet, UCIe, and 2D thermal planner.")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--die-width-mm", type=float, default=20.0)
    parser.add_argument("--die-height-mm", type=float, default=20.0)
    parser.add_argument("--die-power-w", type=float, default=65.0)
    parser.add_argument("--die-sram-gb", type=float, default=4.5)
    parser.add_argument("--ucie", default="advanced_2p5d", choices=list(UCIE_PROFILES))
    parser.add_argument("--ambient-c", type=float, default=35.0)
    parser.add_argument("--output", default="", help="Optional JSON output path")
    args = parser.parse_args(argv)

    rep = plan_chiplet_package(
        rows=args.rows,
        cols=args.cols,
        die_width_mm=args.die_width_mm,
        die_height_mm=args.die_height_mm,
        die_power_w=args.die_power_w,
        die_sram_gb=args.die_sram_gb,
        ucie_profile=args.ucie,
        ambient_c=args.ambient_c,
    )
    payload = asdict(rep)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
