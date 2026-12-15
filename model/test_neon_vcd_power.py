"""Unit tests for tools/neon_vcd_power.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_vcd_power as nvp

SAMPLE_VCD = """$timescale 1ps $end
$scope module tb $end
$var wire 1 ! clk $end
$var wire 4 " data $end
$upscope $end
$enddefinitions $end
#0
0!
b0000 "
#500
1!
b0101 "
#1000
0!
b1111 "
#1500
1!
b1010 "
#2000
0!
b0000 "
"""


def test_parse_vcd_toggles_and_duty():
    ts, end_t, sigs = nvp.parse_vcd(SAMPLE_VCD)
    assert ts == 1.0
    assert end_t == 2000
    assert sigs["!"].toggles == 4
    assert abs(sigs["!"].duty_cycle - 0.5) < 1e-6
    # 0000 -> 0101 (2) -> 1111 (2) -> 1010 (2) -> 0000 (2) = 8 bit transitions
    assert sigs['"'].toggles == 8


def test_estimate_vcd_power_and_sta_tcl():
    rep = nvp.estimate_vcd_power(
        SAMPLE_VCD,
        clock_mhz=1000.0,
        vdd_v=0.7,
        cap_ff_per_bit=15.0,
        leakage_power_mw=2.0,
        tokens_per_sec=1000.0,
    )
    assert rep.cycles == 2.0
    assert rep.total_bits == 5
    assert rep.dynamic_power_mw > 0.0
    assert rep.total_power_mw > rep.leakage_power_mw
    assert rep.tokens_per_sec_per_watt is not None and rep.tokens_per_sec_per_watt > 0
    assert rep.mj_per_token is not None and rep.mj_per_token > 0

    _, _, sigs = nvp.parse_vcd(SAMPLE_VCD)
    tcl = nvp.generate_opensta_activity_tcl(sigs, rep.cycles)
    assert "set_power_activity" in tcl
    assert "tb.clk" in tcl


def test_cli_roundtrip(tmp_path):
    vcd = tmp_path / "sim.vcd"
    out = tmp_path / "power.json"
    tcl = tmp_path / "act.tcl"
    vcd.write_text(SAMPLE_VCD)
    rc = nvp.main([str(vcd), "--clock-mhz", "1000", "--tps", "500", "--emit-sta-tcl", str(tcl), "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["signal_count"] == 2
    assert tcl.exists()
