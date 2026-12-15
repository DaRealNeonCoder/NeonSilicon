"""Unit tests for tools/neon_synth_opt.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_synth_opt as nso


def test_format_abc_script():
    s = nso.format_abc_script(("b", "rw", "rf"), target_delay_ps=1200.0)
    assert s.startswith("strash; b; rw; rf; map -D 1200.0; topo; stime")


def test_parse_yosys_abc_output():
    sample = """
    ABC: WireLoad = "none"  Gates = 412 ( 12.1 %)   Cap = 1.2 ff   Area = 540.50 ( 98.0 %)   Delay = 1485.25 ps
    Number of cells:                412
    Chip area for module '\\grid_acc': 542.750000
    """
    delay, area, cells = nso.parse_yosys_abc_output(sample)
    assert delay == 1485.25
    assert area == 542.75
    assert cells == 412


def test_surrogate_optimize_and_pareto():
    report = nso.optimize_recipes("grid_acc", pdk="asap7", iterations=15, seed=7, mode="surrogate")
    assert len(report.trials) == len(nso.SEED_RECIPES) + 15
    assert len(report.pareto) >= 1
    assert report.best_delay is not None
    assert report.best_area is not None
    assert report.best_adp is not None
    # Pareto frontier must be strictly decreasing in area as delay increases
    for a, b in zip(report.pareto, report.pareto[1:]):
        assert a.delay_ps <= b.delay_ps
        assert a.area_um2 > b.area_um2


def test_cli_json_output(tmp_path):
    out = tmp_path / "synth_opt.json"
    rc = nso.main(["--top", "mxdot_fma", "--pdk", "asap7", "--iterations", "5", "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["top_module"] == "mxdot_fma"
    assert len(data["pareto"]) >= 1
