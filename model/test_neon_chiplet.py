"""Unit tests for tools/neon_chiplet.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_chiplet as nc


def test_solve_thermal_grid_symmetry():
    grid = [[50.0, 50.0], [50.0, 50.0]]
    temps = nc.solve_thermal_grid_2d(grid, die_w_mm=20.0, die_h_mm=20.0, ambient_c=30.0)
    assert len(temps) == 2 and len(temps[0]) == 2
    assert temps[0][0] == temps[0][1] == temps[1][0] == temps[1][1]
    assert temps[0][0] > 30.0


def test_hotspot_export(tmp_path):
    dies = [
        nc.ChipletDie("die_0_0", 0, 0, 20.0, 20.0, 60.0, 4.5),
        nc.ChipletDie("die_0_1", 0, 1, 20.0, 20.0, 65.0, 4.5),
    ]
    flp = tmp_path / "pkg.flp"
    ptrace = tmp_path / "pkg.ptrace"
    nc.export_hotspot_files(dies, flp, ptrace)
    assert "die_0_0" in flp.read_text()
    assert "65.0000" in ptrace.read_text()


def test_plan_chiplet_package_and_cli(tmp_path):
    rep = nc.plan_chiplet_package(rows=2, cols=2, die_power_w=60.0, ucie_profile="advanced_2p5d")
    assert rep.die_count == 4
    assert rep.inter_die_bw_gbps > 0
    assert rep.max_hop_latency_ns > 0
    assert rep.peak_temp_c > rep.ambient_c

    out = tmp_path / "chiplet.json"
    rc = nc.main(["--rows", "2", "--cols", "2", "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["die_count"] == 4
