"""Unit and real Yosys LEC + SKY130 synth tests for tools/neon_datapath_opt.py."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_datapath_opt as ndo
import neon_synth_opt as nso


def test_parse_and_verilog_emit():
    expr = ndo.parse_expr("a * 12 + b * 12 + c")
    assert expr.variables() == {"a", "b", "c"}
    v = ndo.emit_datapath_verilog("demo", expr, sorted(expr.variables()), width=16)
    assert "module demo" in v
    assert "assign y =" in v


def test_egraph_strength_reduction_and_identities():
    # Power-of-two strength reduction: x * 8 -> x << 3
    rep = ndo.optimize_datapath("x * 8 + 0", width=16, run_lec=False, run_synth=False)
    assert rep.measurement_kind == "analytical_proxy"
    assert "*" not in rep.optimized_expr
    assert "<< 3" in rep.optimized_expr
    assert rep.analytical_cost_after < rep.analytical_cost_before

    # Shift-sub strength reduction: x * 7 -> (x << 3) - x
    rep7 = ndo.optimize_datapath("x * 7", width=16, run_lec=False, run_synth=False)
    assert "*" not in rep7.optimized_expr
    assert "<< 3" in rep7.optimized_expr

    # Bit-width pruning: x << 16 on 16-bit datapath -> 0
    rep_prune = ndo.optimize_datapath("(x << 8) << 8", width=16, run_lec=False, run_synth=False)
    assert rep_prune.optimized_expr == "0"


def test_egraph_factor_common_multiplier_and_csa3():
    rep = ndo.optimize_datapath("a * 12 + b * 12 + c", width=16, run_lec=False, run_synth=False)
    assert "factor_common_mul" in rep.rules_applied
    assert "strength_reduce_shift_add" in rep.rules_applied
    assert "csa3_group" in rep.rules_applied
    assert "*" not in rep.optimized_expr
    assert "csa3(" in rep.optimized_expr
    assert rep.analytical_cost_after < rep.analytical_cost_before


@pytest.mark.skipif(
    shutil.which("yosys") is None or not nso.find_liberty("sky130"),
    reason="Requires Yosys and SKY130 Liberty file",
)
def test_real_yosys_lec_and_sky130_synth_datapath(tmp_path):
    out_json = tmp_path / "dp.json"
    out_dir = tmp_path / "dp_v"
    rc = ndo.main([
        "--name", "mac12",
        "--expr", "a * 12 + b * 12 + c",
        "--width", "16",
        "--pdk", "sky130",
        "--out-dir", str(out_dir),
        "--output", str(out_json),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text())
    assert data["measurement_kind"] == "post_synth_extracted"
    assert data["lec_status"] in ("PASS", "PASS_SAT")
    assert data["lec_unproven_equiv"] == 0
    assert data["gold_area_um2"] > 0
    assert data["gate_area_um2"] > 0
    assert data["gate_area_um2"] < data["gold_area_um2"]
    assert data["area_savings_pct"] > 0
    assert Path(data["gold_verilog"]).exists()
    assert Path(data["gate_verilog"]).exists()


@pytest.mark.skipif(
    shutil.which("yosys") is None,
    reason="Requires Yosys",
)
def test_real_yosys_lec_csa_and_shift_sub():
    rep = ndo.optimize_datapath(
        "a * 7 + b * 7 + c",
        width=12,
        name="mac7",
        run_lec=True,
        run_synth=False,
    )
    assert rep.measurement_kind == "analytical_proxy"
    assert rep.lec_status in ("PASS", "PASS_SAT")
    assert "*" not in rep.optimized_expr
