"""Unit & integration tests for tools/neon_vcd_power.py (v2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_vcd_power as nvp

SAMPLE_VCD = """$timescale 1ps $end
$scope module tb $end
$scope module dut $end
$var wire 1 ! clk $end
$var wire 4 " data $end
$upscope $end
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

SAMPLE_REPORT_POWER = """
Group                    Internal    Switching      Leakage        Total
                            Power        Power        Power        Power (Watts)
------------------------------------------------------------------------
Sequential           1.980080e-03 6.461959e-08 9.284944e-09 1.980154e-03  56.5%
Combinational        8.981028e-06 8.192492e-06 2.932061e-08 1.720284e-05   0.5%
Clock                6.890413e-04 8.184330e-04 3.169732e-08 1.507506e-03  43.0%
Macro                0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00   0.0%
Pad                  0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00   0.0%
------------------------------------------------------------------------
Total                2.678104e-03 8.266901e-04 7.029792e-08 3.504865e-03 100.0%
                            76.4%        23.6%         0.0%
"""


def test_parse_vcd_toggles_and_duty():
    ts, end_t, sigs = nvp.parse_vcd(SAMPLE_VCD)
    assert ts == 1.0
    assert end_t == 2000
    assert sigs["!"].toggles == 4
    assert abs(sigs["!"].duty_cycle - 0.5) < 1e-6
    # 0000 -> 0101 (2) -> 1111 (2) -> 1010 (2) -> 0000 (2) = 8 bit transitions
    assert sigs['"'].toggles == 8


def test_estimate_vcd_power_is_strictly_labeled_analytical_proxy():
    rep = nvp.estimate_vcd_power(
        SAMPLE_VCD,
        clock_mhz=1000.0,
        vdd_v=0.7,
        cap_ff_per_bit=15.0,
        leakage_power_mw=2.0,
        tokens_per_sec=1000.0,
    )
    assert rep.measurement_kind == "analytical_proxy"
    assert rep.model_kind == "analytical_vcd_proxy"
    assert rep.cycles == 2.0
    assert rep.total_bits == 5
    assert rep.dynamic_power_mw > 0.0
    assert rep.total_power_mw > rep.leakage_power_mw
    assert rep.tokens_per_sec_per_watt is not None and rep.tokens_per_sec_per_watt > 0
    assert rep.mj_per_token is not None and rep.mj_per_token > 0


def test_generate_opensta_activity_tcl_maps_to_get_nets():
    _, _, sigs = nvp.parse_vcd(SAMPLE_VCD)
    tcl = nvp.generate_opensta_activity_tcl(
        sigs,
        cycles=2.0,
        strip_scope_prefix="tb.dut",
    )
    assert "get_nets -quiet {clk}" in tcl
    assert "get_nets -quiet {data[0]}" in tcl
    assert "get_pins -quiet -of_objects $_nets" in tcl
    assert "set_power_activity -pins $_pins" in tcl
    assert "[get_pins -quiet tb.dut.clk]" not in tcl


def test_map_vcd_signal_to_net_custom_map():
    sig = nvp.SignalActivity(id_code="a", name="alu_out[7:0]", scope="tb.dut.u0", width=8)
    assert nvp.map_vcd_signal_to_net(sig, strip_scope_prefix="tb.dut") == "u0/alu_out"
    assert nvp.map_vcd_signal_to_net(sig, net_map={sig.full_name: "_0042_"}) == "_0042_"


def test_parse_opensta_power_report():
    parsed = nvp.parse_opensta_power_report(SAMPLE_REPORT_POWER)
    assert abs(parsed["total_w"] - 3.504865e-3) < 1e-10
    assert abs(parsed["internal_w"] - 2.678104e-3) < 1e-10
    assert abs(parsed["switching_w"] - 8.266901e-4) < 1e-10
    assert abs(parsed["leakage_w"] - 7.029792e-8) < 1e-13
    assert "Clock" in parsed["groups"]
    assert "Sequential" in parsed["groups"]


def test_build_opensta_vcd_power_tcl():
    tcl = nvp.build_opensta_vcd_power_tcl(
        top_module="tt_um_neon_mxdot",
        netlist_path="design.nl.v",
        liberty_paths=["std.lib"],
        spef_path="design.spef",
        sdc_path="design.sdc",
        vcd_path="sim.vcd",
        scope="tb/dut",
    )
    assert "read_liberty" in tcl
    assert "read_verilog" in tcl
    assert "link_design tt_um_neon_mxdot" in tcl
    assert "read_spef" in tcl
    assert "read_sdc" in tcl
    assert "read_vcd -scope {tb/dut}" in tcl
    assert "report_power -digits 6" in tcl


def test_cli_roundtrip_analytical(tmp_path):
    vcd = tmp_path / "sim.vcd"
    out = tmp_path / "power.json"
    tcl = tmp_path / "act.tcl"
    vcd.write_text(SAMPLE_VCD)
    rc = nvp.main(
        [
            str(vcd),
            "--clock-mhz",
            "1000",
            "--tps",
            "500",
            "--strip-scope",
            "tb.dut",
            "--emit-sta-tcl",
            str(tcl),
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["signal_count"] == 2
    assert data["measurement_kind"] == "analytical_proxy"
    assert data["model_kind"] == "analytical_vcd_proxy"
    assert "get_nets -quiet {clk}" in tcl.read_text()


def test_real_opensta_vcd_power_on_e2m1_mul(tmp_path):
    """Integration test: run real OpenSTA read_vcd on e2m1_mul_asic if PDK+LibreLane exist."""
    run_dir = ROOT / "asic" / "e2m1_mul" / "runs" / "latest" / "final"
    lib_candidates = sorted(
        (Path.home() / ".ciel" / "ciel" / "gf180mcu").rglob("*gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib")
    ) if (Path.home() / ".ciel" / "ciel" / "gf180mcu").exists() else []
    if not (run_dir / "nl" / "e2m1_mul_asic.nl.v").exists() or not lib_candidates or not (ROOT / "asic" / "librelane.sh").exists():
        pytest.skip("LibreLane / gf180mcuD PDK not installed in this environment")

    vcd_path = tmp_path / "e2m1.vcd"
    vcd_path.write_text(
        "$timescale 1ns $end\n"
        "$scope module tb $end\n"
        "$scope module dut $end\n"
        "$var wire 1 ! clk $end\n"
        "$var wire 8 \" a_in [7:0] $end\n"
        "$var wire 4 # w_in [3:0] $end\n"
        "$upscope $end\n"
        "$upscope $end\n"
        "$enddefinitions $end\n"
        "#0\n0!\nb00000000 \"\nb0000 #\n"
        "#10\n1!\n"
        "#20\n0!\nb01010101 \"\nb1010 #\n"
        "#30\n1!\n"
        "#40\n0!\nb11110000 \"\nb0101 #\n"
        "#50\n1!\n",
        encoding="utf-8",
    )

    rep = nvp.run_opensta_vcd_power(
        top_module="e2m1_mul_asic",
        netlist_path=run_dir / "nl" / "e2m1_mul_asic.nl.v",
        liberty_paths=[lib_candidates[0]],
        spef_path=run_dir / "spef" / "nom" / "e2m1_mul_asic.nom.spef",
        sdc_path=run_dir / "sdc" / "e2m1_mul_asic.sdc",
        vcd_path=vcd_path,
        scope="tb/dut",
        workdir=tmp_path,
    )
    assert rep.measurement_kind == "post_route_extracted"
    assert rep.model_kind == "opensta_read_vcd"
    assert rep.total_power_w > 0.0
    assert rep.total_power_mw > 0.0
    assert rep.activity_source == "vcd"
