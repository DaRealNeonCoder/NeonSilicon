"""Unit and real Yosys+ABC integration tests for tools/neon_synth_opt.py."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_synth_opt as nso


def test_format_abc_script():
    s = nso.format_abc_script(("b", "rw", "rf"), target_delay_ps=1200.0)
    assert s.startswith("strash; b; rw; rf; map -D 1200.0; topo; stime")


def test_format_yosys_abc_script_expands_aliases_and_retime():
    lines = nso.format_yosys_abc_script(
        ("b", "rw", "rw -z", "rf -z", "rs"),
        target_delay_ps=2500.0,
        retime=True,
    )
    assert lines[0] == "strash"
    assert "balance" in lines
    assert "rewrite" in lines
    assert "rewrite -z" in lines
    assert "refactor -z" in lines
    assert "resub" in lines
    assert "retime -o -D 2500.0" in lines
    assert "&nf -D 2500.0" in lines
    assert lines[-2:] == ["topo", "stime"]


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


def test_parse_yosys_071_table_output():
    sample = """
    ABC: WireLoad = "none"  Gates =     81 (  0.0 %)   Cap =  4.1 ff ( 20.3 %)   Area =      778.25 ( 59.3 %)   Delay =  1775.59 ps  ( 12.3 %)
          158 2.96E+03 cells
       Chip area for module '\\sync_fifo': 2960.339200
    """
    delay, area, cells = nso.parse_yosys_abc_output(sample)
    assert delay == 1775.59
    assert area == 2960.3392
    assert cells == 158


def test_surrogate_optimize_and_pareto():
    report = nso.optimize_recipes("grid_acc", pdk="asap7", iterations=15, seed=7, mode="surrogate")
    assert report.measurement_kind == "analytical_proxy"
    assert all(t.measurement_kind == "analytical_proxy" for t in report.trials)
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
    assert data["measurement_kind"] == "analytical_proxy"
    assert len(data["pareto"]) >= 1


@pytest.mark.skipif(
    shutil.which("yosys") is None or not nso.find_liberty("sky130"),
    reason="Requires Yosys and SKY130 Liberty file",
)
def test_real_yosys_abc_e2m1_mul_sky130(tmp_path):
    rtl = str(ROOT / "rtl" / "mx" / "e2m1_mul.sv")
    out = tmp_path / "e2m1_sky130.json"
    rc = nso.main([
        "--top", "e2m1_mul",
        "--pdk", "sky130",
        "--rtl", rtl,
        "--iterations", "4",
        "--seed", "11",
        "--output", str(out),
    ])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["measurement_kind"] == "post_synth_extracted"
    assert data["mode"] == "yosys"
    assert data["frontend"] in ("read_slang", "read_verilog_sv")
    assert len(data["pareto"]) >= 1
    assert data["best_delay"]["delay_ps"] > 0
    assert data["best_area"]["area_um2"] > 0
    assert data["best_area"]["cell_count"] > 0


@pytest.mark.skipif(
    shutil.which("yosys") is None or not nso.find_liberty("sky130"),
    reason="Requires Yosys and SKY130 Liberty file",
)
def test_real_yosys_abc_sync_fifo_retime_and_fallback():
    rtl = str(ROOT / "rtl" / "common" / "sync_fifo.sv")
    report = nso.optimize_recipes(
        top_module="sync_fifo",
        pdk="sky130",
        iterations=3,
        seed=5,
        mode="yosys",
        rtl_files=[rtl],
        enable_retime=True,
        use_slang=False,
        params={"DATA_W": 8, "DEPTH": 8},
    )
    assert report.measurement_kind == "post_synth_extracted"
    assert report.frontend == "read_verilog_sv"
    assert report.best_adp is not None
    assert report.best_adp.cell_count > 0
    assert report.best_adp.area_um2 > 0
    assert report.best_adp.delay_ps > 0
