"""Unit & integration tests for tools/neon_mcmm.py and tools/neon_power_signoff.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_mcmm as mcmm
import neon_power_signoff as pwr_signoff


SAMPLE_CHECK_SETUP_FAIL = """
=== CHECK_SETUP ===
Warning: There are 2 unconstrained endpoints.
  u_core/reg_a/D
  u_core/reg_b/D
Warning: There are 1 registers with no clock.
  u_core/orphan_ff/CLK
Warning: There are 2 input ports missing set_input_delay.
  in_a
  in_b
=== TIMING_METRICS ===
worst slack max -0.45
worst slack min 0.12
tns max -1.20
tns min 0.00
"""

SAMPLE_CHECK_SETUP_CLEAN = """
=== CHECK_SETUP ===
=== TIMING_METRICS ===
worst slack max 1.25
worst slack min 0.31
tns max 0.00
tns min 0.00
"""

SAMPLE_COUPLED_SPEF = """
*SPEF "IEEE 1481-1998"
*C_UNIT 1 PF
*R_UNIT 1 OHM
*NAME_MAP
*1 net_victim
*2 net_agg_a
*3 net_agg_b

*D_NET *1 0.15
*CONN
*I u1:Y O
*I u2:A I
*CAP
1 *1:1 0.020
2 *1:2 0.010
3 *1:1 *2:1 0.080
4 *1:2 *3:1 0.040
*RES
1 *1:1 *1:2 200.0
*END
"""

SAMPLE_PDNSIM_OUTPUT = """
=== CHECK_POWER_GRID ===
[INFO PSM-0040] All shapes on net VPWR are connected.
CHECK_POWER_GRID_RC: 1
=== ANALYZE_POWER_GRID ===
########## IR report #################
Net              : VPWR
Corner           : default
Total power      : 3.50e-03 W
Supply voltage   : 1.80e+00 V
Worstcase voltage: 1.79e+00 V
Average voltage  : 1.80e+00 V
Average IR drop  : 6.03e-05 V
Worstcase IR drop: 2.40e-04 V
Percentage drop  : 0.01 %
######################################
DIE_AREA_UM: 677.100 225.800
"""


def test_parse_sdc_lint_detects_hard_gate_violations():
    res = mcmm.parse_sdc_lint(SAMPLE_CHECK_SETUP_FAIL)
    assert not res.passed
    assert len(res.unconstrained_endpoints) == 2
    assert len(res.no_clock_registers) == 1
    assert len(res.no_input_delay_ports) == 2
    assert res.hard_gate_violations == 3

    clean = mcmm.parse_sdc_lint(SAMPLE_CHECK_SETUP_CLEAN)
    assert clean.passed
    assert clean.hard_gate_violations == 0
    assert clean.total_violations == 0


def test_parse_sta_timing_metrics():
    t = mcmm.parse_sta_timing_metrics(SAMPLE_CHECK_SETUP_FAIL)
    assert t["wns_max_ns"] == -0.45
    assert t["wns_min_ns"] == 0.12
    assert t["tns_max_ns"] == -1.20
    assert t["tns_min_ns"] == 0.0


def test_build_scenario_tcl_ocv_and_pocv_modes(tmp_path):
    fake_lib_no_lvf = tmp_path / "std.lib"
    fake_lib_no_lvf.write_text("library(std) { cell(INV) {} }\n", encoding="utf-8")
    fake_lib_lvf = tmp_path / "std_lvf.lib"
    fake_lib_lvf.write_text("library(std) { ocv_sigma_cell_rise(t) {} }\n", encoding="utf-8")

    assert not mcmm.detect_lvf_in_liberty([fake_lib_no_lvf])
    assert mcmm.detect_lvf_in_liberty([fake_lib_lvf])

    c_ocv = mcmm.CornerSpec(
        name="nom_tt",
        pvt="tt_025C_1v80",
        rc="nom",
        liberty_paths=[str(fake_lib_no_lvf)],
        spef_path=str(tmp_path / "d.spef"),
        early_derate=0.95,
        late_derate=1.05,
    )
    m_shift = mcmm.ModeSpec(
        name="scan_shift",
        sdc_path=str(tmp_path / "d.sdc"),
        case_analysis={"scan_en": "1"},
    )
    tcl_ocv, ocv_mode = mcmm.build_scenario_tcl("top", tmp_path / "d.nl.v", c_ocv, m_shift)
    assert ocv_mode == "calibrated_ocv_derate"
    assert "set_timing_derate -early 0.9500" in tcl_ocv
    assert "set_timing_derate -late 1.0500" in tcl_ocv
    assert "set_case_analysis 1" in tcl_ocv
    assert "check_setup -verbose" in tcl_ocv

    c_pocv = mcmm.CornerSpec(
        name="nom_tt_lvf",
        pvt="tt_025C_1v80",
        rc="nom",
        liberty_paths=[str(fake_lib_lvf)],
        spef_path=str(tmp_path / "d.spef"),
        pocv_sigma=3.0,
    )
    tcl_pocv, pocv_mode = mcmm.build_scenario_tcl("top", tmp_path / "d.nl.v", c_pocv, m_shift)
    assert pocv_mode == "pocv_lvf"
    assert "set_pocv_sigma_factor 3.000" in tcl_pocv


def test_parse_coupled_spef_miller_delta_delay():
    rep = mcmm.parse_coupled_spef(
        SAMPLE_COUPLED_SPEF,
        coupling_threshold_ff=0.01,
        driver_res_ohm=500.0,
        miller_factor=2.0,
    )
    assert rep.measurement_kind == "post_route_extracted"
    assert rep.total_nets == 1
    assert rep.coupled_nets == 1
    assert rep.total_coupling_caps == 2
    v = rep.top_victims[0]
    assert v.victim_net == "net_victim"
    # C_gnd = 20 + 10 = 30 fF, C_cc = 80 + 40 = 120 fF -> ratio = 120/150 = 0.8
    assert abs(v.ground_cap_ff - 30.0) < 1e-4
    assert abs(v.coupling_cap_ff - 120.0) < 1e-4
    assert abs(v.coupling_ratio - 0.8) < 1e-4
    # R_eff = 500 + 0.5*200 = 600 Ohm; delta = 2.0 * 600 * 120 * 1e-3 = 144.0 ps
    assert abs(v.miller_delta_delay_ps - 144.0) < 1e-3
    assert v.top_aggressors[0]["aggressor_net"] == "net_agg_a"


def test_parse_pdnsim_output_and_thermal_convergence(tmp_path):
    pdn, die_um = pwr_signoff.parse_pdnsim_output(SAMPLE_PDNSIM_OUTPUT, power_net="VPWR", vdd_v=1.8)
    assert pdn.pg_connected is True
    assert abs(pdn.worstcase_ir_drop_v - 2.4e-4) < 1e-9
    assert abs(pdn.percentage_drop - 0.01) < 1e-6
    assert die_um == (677.1, 225.8)

    # High-power stress test to exercise multi-iteration leakage-temperature convergence (< 0.5 C)
    therm = pwr_signoff.run_thermal_coupling_loop(
        dynamic_power_w=40.0,
        base_leakage_power_w=2.0,
        die_width_mm=10.0,
        die_height_mm=10.0,
        grid_rows=2,
        grid_cols=2,
        ambient_c=35.0,
        thermal_tol_c=0.5,
        export_hotspot_dir=tmp_path,
    )
    assert therm.converged is True
    assert therm.final_delta_c < 0.5
    assert therm.peak_temp_c > therm.ambient_c
    assert Path(therm.hotspot_flp_path).exists()
    assert Path(therm.hotspot_ptrace_path).exists()


def test_real_mcmm_and_pdnsim_on_e2m1_mul(tmp_path):
    """Integration test: real OpenSTA MCMM + OpenROAD PDNSim on e2m1_mul_asic."""
    run_dir = ROOT / "asic" / "e2m1_mul" / "runs" / "latest"
    if not (run_dir / "final" / "odb" / "e2m1_mul_asic.odb").exists() or not (ROOT / "asic" / "librelane.sh").exists():
        pytest.skip("e2m1_mul post-route run or LibreLane not available")

    top, nl, sdc, corners = mcmm.discover_run_corners(
        run_dir,
        early_derate=1.0,
        late_derate=1.0,
        max_corners=2,
    )
    if not corners:
        pytest.skip("gf180mcuD Liberty files not found under ~/.ciel")

    modes = mcmm.build_default_modes(sdc, ("func",))
    rep = mcmm.run_mcmm(top, nl, corners, modes, workdir=tmp_path)
    assert rep.measurement_kind == "post_route_extracted"
    assert len(rep.scenarios) == len(corners)
    assert rep.sdc_hard_gate_passed is True
    assert rep.worst_setup_wns_ns is not None
    assert rep.worst_hold_wns_ns is not None
    assert rep.overall_status in ("PASS", "FAIL")

    # Run closed-loop power signoff on e2m1_mul (GF180MCU 5V VDD net)
    signoff = pwr_signoff.run_power_signoff(
        top_module=top,
        netlist_path=nl,
        odb_path=run_dir / "final" / "odb" / "e2m1_mul_asic.odb",
        liberty_paths=corners[0].liberty_paths,
        spef_path=corners[0].spef_path,
        sdc_path=sdc,
        power_net="VDD",
        vdd_v=corners[0].voltage_v or 5.0,
        workdir=tmp_path,
    )
    assert signoff.measurement_kind == "post_route_extracted"
    assert signoff.pg_connectivity_passed is True
    assert signoff.ir_drop_gate_passed is True
    assert signoff.thermal_converged is True
    assert signoff.overall_status == "PASS"
