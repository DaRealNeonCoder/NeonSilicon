"""Unit, integration, and CLI tests for tools/neon_signoff.py (Part 2 A3)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools import neon_signoff
from tools.neon_signoff import (
    GATE_SPECS,
    MEASUREMENT_KINDS,
    evaluate_signoff,
    format_console_summary,
    render_scorecard_html,
    scrape_run_dir,
    validate_metrics21,
)
from tools.neon_pnr_report import (
    build_report_bundle,
    parse_checks_report,
    parse_pnr_summary,
    render_dashboard_html,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPT = REPO_ROOT / "tools" / "neon_signoff.py"


CLEAN_METRICS: dict = {
    "design": "clean_block",
    "design__lint_error__count": 0,
    "design__lint_warning__count": 0,
    "design__inferred_latch__count": 0,
    "design__max_slew_violation__count": 0,
    "design__max_cap_violation__count": 0,
    "design__max_fanout_violation__count": 0,
    "timing__setup__ws": 0.5,
    "timing__setup__wns": 0.0,
    "timing__hold__ws": 0.1,
    "timing__hold__wns": 0.0,
    "timing__setup__ws__corner:nom_tt_025C_1v80": 0.5,
    "timing__setup__wns__corner:nom_tt_025C_1v80": 0.0,
    "timing__setup_vio__count__corner:nom_tt_025C_1v80": 0,
    "timing__hold__ws__corner:nom_tt_025C_1v80": 0.1,
    "timing__hold__wns__corner:nom_tt_025C_1v80": 0.0,
    "timing__hold_vio__count__corner:nom_tt_025C_1v80": 0,
    "timing__setup__ws__corner:max_ss_100C_1v60": 0.2,
    "timing__setup_vio__count__corner:max_ss_100C_1v60": 0,
    "timing__hold__ws__corner:max_ss_100C_1v60": 0.05,
    "timing__hold_vio__count__corner:max_ss_100C_1v60": 0,
    "route__drc_errors": 0,
    "magic__drc_error__count": 0,
    "klayout__drc_error__count": 0,
    "design__xor_difference__count": 0,
    "design__lvs_error__count": 0,
    "route__antenna_violation__count": 0,
    "antenna__violating__nets": 0,
    "antenna__violating__pins": 0,
    "design_powergrid__drop__worst": 0.001,
    "design__power_grid_violation__count": 0,
    "design__disconnected_pin__count": 0,
    "design__die__area": 10000.0,
    "design__instance__area__stdcell": 5000.0,
    "design__instance__count__stdcell": 500,
}

CLEAN_EVIDENCE: dict = {
    "cdc": {"violations": 0, "rdc_violations": 0, "source": "neon_lint_cdc"},
    "sdc": {"errors": 0, "unconstrained_endpoints": 0},
    "verif": {
        "passed": True,
        "tests_total": 10,
        "tests_passed": 10,
        "tests_failed": 0,
        "coverage_pct": 97.5,
    },
    "formal": {"properties": 4, "counterexamples": 0, "passed": True},
    "lec": {"passed": True, "mismatches": 0, "cells_compared": 100},
    "si": {"violations": 0, "glitch_violations": 0, "delta_delay_violations": 0},
    "sdf": {
        "passed": True,
        "bit_exact": True,
        "timing_violations": 0,
        "x_prop_failures": 0,
    },
    "dft": {"applicable": True, "stuck_at_coverage_pct": 99.1, "mbist_passed": True},
}


def _gates(sc: dict) -> dict[str, dict]:
    return {g["id"]: g for g in sc["gates"]}


def _status(sc: dict, gate_id: str) -> str:
    return _gates(sc)[gate_id]["status"]


def _clean_scorecard(**overrides) -> dict:
    evidence = dict(CLEAN_EVIDENCE)
    metrics = dict(CLEAN_METRICS)
    for key, value in overrides.items():
        if key in evidence:
            evidence[key] = value
        elif key == "metrics":
            metrics = value
        else:
            raise KeyError(key)
    return evaluate_signoff(metrics=metrics, **evidence)


# ---------------------------------------------------------------------------
# METRICS2.1 validation / normalization
# ---------------------------------------------------------------------------


def test_validate_metrics21_librelane_flat():
    payload = {
        "design__instance__count__stdcell": 500,
        "design__instance__area__stdcell": 1200.5,
        "design__die__area": 4000.0,
        "design__instance__utilization__stdcell": 0.42,
        "design__lint_error__count": 0,
        "design__lint_warning__count": 2,
        "design__inferred_latch__count": 1,
        "design__max_slew_violation__count": 7,
        "design__max_cap_violation__count": 1,
        "design__max_fanout_violation__count": 0,
        "timing__setup__ws__corner:nom_tt_025C_1v80": -0.25,
        "timing__setup__wns__corner:nom_tt_025C_1v80": -0.25,
        "timing__hold__ws__corner:nom_tt_025C_1v80": 0.11,
        "route__drc_errors": 0,
        "magic__drc_error__count": 3,
        "klayout__drc_error__count": 0,
        "design__lvs_error__count": 1,
        "antenna__violating__nets": 2,
        "antenna__violating__pins": 4,
        "design_powergrid__drop__worst": 0.02,
        "design__power_grid_violation__count": 1,
    }
    rec = validate_metrics21(payload)
    assert rec["schema"] == "METRICS2.1"
    assert rec["valid"] is True
    assert rec["source_format"] == "librelane_flat"
    assert rec["measurement_kind"] == "post_route_extracted"
    assert rec["timing"]["corner_count"] == 1
    corner = rec["timing"]["corners"]["nom_tt_025C_1v80"]
    assert corner["setup_ws_ns"] == pytest.approx(-0.25)
    assert corner["hold_ws_ns"] == pytest.approx(0.11)
    assert rec["drv"]["max_slew_violations"] == 7
    assert rec["drv"]["max_cap_violations"] == 1
    assert rec["drv"]["max_fanout_violations"] == 0
    assert rec["lint"]["warnings"] == 2
    assert rec["lint"]["inferred_latches"] == 1
    assert rec["drc"]["total_violations"] == 3
    assert rec["lvs"]["errors"] == 1
    assert rec["antenna"]["violation_count"] == 4
    assert rec["power_grid"]["worst_drop_v"] == pytest.approx(0.02)
    assert rec["power_grid"]["violation_count"] == 1
    assert rec["power_grid"]["inferred_vdd_v"] == pytest.approx(1.8)
    assert rec["area"]["cell_count"] == 500
    assert rec["area"]["utilization_pct"] == pytest.approx(42.0)


def test_validate_metrics21_ad_hoc_openroad_and_declared_kind():
    adhoc = {
        "wns_ns": -0.05,
        "tns_ns": -0.8,
        "hold_wns_ns": 0.02,
        "drc_violations": 2,
        "lvs_errors": 0,
        "antenna_violations": 0,
        "max_slew_violations": 3,
        "max_cap_violations": 0,
        "max_fanout_violations": 0,
        "ir_drop_worst_v": 0.004,
        "vdd_v": 1.8,
        "die_area_um2": 1234.5,
        "cell_count": 77,
    }
    rec = validate_metrics21(adhoc)
    assert rec["valid"] is True
    assert rec["source_format"] == "ad_hoc"
    # Ad-hoc payloads default to the conservative pre-route estimate kind.
    assert rec["measurement_kind"] == "pre_route_estimate"
    assert rec["timing"]["setup_wns_ns"] == pytest.approx(-0.05)
    assert rec["timing"]["hold_wns_ns"] == pytest.approx(0.02)
    assert rec["drc"]["route_drc_errors"] == 2
    assert rec["lvs"]["errors"] == 0
    assert rec["antenna"]["violation_count"] == 0
    assert rec["drv"]["max_slew_violations"] == 3
    assert rec["power_grid"]["worst_drop_v"] == pytest.approx(0.004)
    assert rec["power_grid"]["inferred_vdd_v"] == pytest.approx(1.8)
    assert rec["area"]["die_area_um2"] == pytest.approx(1234.5)

    declared = dict(adhoc, measurement_kind="post_route_extracted")
    rec2 = validate_metrics21(declared)
    assert rec2["valid"] is True
    assert rec2["measurement_kind"] == "post_route_extracted"

    rec3 = validate_metrics21(declared, measurement_kind="analytical_proxy")
    assert rec3["measurement_kind"] == "analytical_proxy"

    nested = {
        "design_name": "nested_block",
        "measurement_kind": "ml_surrogate",
        "timing": {"setup_ws_ns": 0.3, "hold_ws_ns": 0.1},
        "drv": {"max_slew_violations": 0, "max_cap_violations": 0, "max_fanout_violations": 0},
        "drc": {"route_drc_errors": 0, "magic_drc_errors": 0},
        "lvs": {"errors": 0},
        "antenna": {"violation_count": 0},
        "power_grid": {"worst_drop_v": 0.001, "vdd_v": 0.8, "violations": 0},
    }
    rec4 = validate_metrics21(nested)
    assert rec4["valid"] is True
    assert rec4["design"] == "nested_block"
    assert rec4["measurement_kind"] == "ml_surrogate"
    assert rec4["drc"]["route_drc_errors"] == 0
    assert rec4["drv"]["max_fanout_violations"] == 0


def test_validate_metrics21_rejects_invalid_payloads():
    assert validate_metrics21(42)["valid"] is False
    assert validate_metrics21({})["valid"] is False
    assert validate_metrics21({"foo": 1, "bar": "x"})["valid"] is False

    bad_kind = validate_metrics21(
        {"design__die__area": 10.0, "measurement_kind": "silicon_oracle"}
    )
    assert bad_kind["valid"] is False
    assert any("measurement_kind" in e for e in bad_kind["errors"])
    assert bad_kind["measurement_kind"] in MEASUREMENT_KINDS

    bad_num = validate_metrics21({"timing__setup__wns": "not-a-number"})
    assert bad_num["valid"] is False
    assert bad_num["errors"]

    nan_payload = {"design__max_slew_violation__count": float("nan")}
    assert validate_metrics21(nan_payload)["valid"] is False

    with pytest.raises(ValueError):
        validate_metrics21({"design__die__area": 1.0}, measurement_kind="bogus")

    bad_json = validate_metrics21("{not json")
    assert bad_json["valid"] is False
    assert bad_json["errors"]


def test_validate_metrics21_real_librelane_fixture():
    real = (
        REPO_ROOT
        / "asic"
        / "e2m1_mul"
        / "runs"
        / "latest"
        / "final"
        / "metrics.json"
    )
    if not real.exists():
        pytest.skip("real LibreLane metrics fixture not present")
    rec = validate_metrics21(real)
    assert rec["valid"] is True
    assert rec["source_format"] == "librelane_flat"
    assert rec["measurement_kind"] == "post_route_extracted"
    assert rec["timing"]["corner_count"] == 9
    assert rec["timing"]["setup_ws_ns"] < 0.0
    assert rec["drv"]["max_slew_violations"] == 10
    assert rec["drc"]["route_drc_errors"] == 0
    assert rec["drc"]["magic_drc_errors"] == 0
    assert rec["lvs"]["errors"] == 0
    assert rec["antenna"]["violation_count"] == 0
    assert rec["power_grid"]["inferred_vdd_v"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Gate logic: PASS / FAIL / SKIPPED / MISSING per gate
# ---------------------------------------------------------------------------


def test_all_14_gates_pass_with_clean_evidence():
    sc = _clean_scorecard()
    assert sc["schema"] == "SIGNOFF_SCORECARD/v1"
    assert [g["id"] for g in sc["gates"]] == [gid for _, gid, _ in GATE_SPECS]
    assert [g["number"] for g in sc["gates"]] == list(range(1, 15))
    assert sc["summary"]["overall"] == "PASS"
    assert sc["summary"]["pass"] == 14
    assert sc["summary"]["fail"] == 0
    assert sc["summary"]["missing"] == 0
    assert sc["measurement_kind"] == "post_route_extracted"
    for gate in sc["gates"]:
        assert gate["status"] == "PASS"
        assert gate["measurement_kind"] in MEASUREMENT_KINDS
        assert gate["reason"]
        assert isinstance(gate["evidence"], dict)
    json.dumps(sc, allow_nan=False)


def test_gate1_rtl_lint_pass_fail_missing():
    assert _status(_clean_scorecard(), "rtl_lint") == "PASS"

    failing = dict(CLEAN_METRICS, design__lint_warning__count=2)
    assert _status(_clean_scorecard(metrics=failing), "rtl_lint") == "FAIL"

    latch = dict(CLEAN_METRICS, design__inferred_latch__count=1)
    assert _status(_clean_scorecard(metrics=latch), "rtl_lint") == "FAIL"

    no_lint = {k: v for k, v in CLEAN_METRICS.items() if "lint" not in k and "latch" not in k}
    assert _status(_clean_scorecard(metrics=no_lint), "rtl_lint") == "MISSING"

    sc = evaluate_signoff(metrics=no_lint, lint={"errors": 0, "warnings": 0, "latches": 0})
    assert _status(sc, "rtl_lint") == "PASS"
    sc_fail = evaluate_signoff(metrics=no_lint, lint={"passed": False})
    assert _status(sc_fail, "rtl_lint") == "FAIL"


def test_gate2_cdc_rdc_pass_fail_skipped_missing(monkeypatch):
    base = evaluate_signoff(metrics=CLEAN_METRICS)
    assert _status(base, "cdc_rdc") == "MISSING"

    assert _status(_clean_scorecard(cdc={"violations": 0}), "cdc_rdc") == "PASS"
    assert _status(_clean_scorecard(cdc={"violations": 2}), "cdc_rdc") == "FAIL"
    assert _status(_clean_scorecard(cdc={"rdc_violations": 1}), "cdc_rdc") == "FAIL"
    assert _status(_clean_scorecard(cdc={"applicable": False}), "cdc_rdc") == "SKIPPED"
    assert _status(_clean_scorecard(cdc={"findings": [{"kind": "cdc"}]}), "cdc_rdc") == "FAIL"

    monkeypatch.setattr(neon_signoff, "_try_run_lint_cdc", lambda paths: None)
    sc = evaluate_signoff(metrics=CLEAN_METRICS, cdc_rtl=["rtl/foo.sv"])
    assert _status(sc, "cdc_rdc") == "MISSING"
    assert "neon_lint_cdc" in _gates(sc)["cdc_rdc"]["reason"]

    monkeypatch.setattr(
        neon_signoff,
        "_try_run_lint_cdc",
        lambda paths: {"violations": 0, "rdc_violations": 0, "source": "neon_lint_cdc"},
    )
    sc_ok = evaluate_signoff(metrics=CLEAN_METRICS, cdc_rtl=["rtl/foo.sv"])
    assert _status(sc_ok, "cdc_rdc") == "PASS"


def test_gate3_sdc_check_timing_pass_fail_missing():
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "sdc_check_timing") == "MISSING"
    assert _status(_clean_scorecard(sdc={"errors": 0}), "sdc_check_timing") == "PASS"
    assert _status(_clean_scorecard(sdc={"unconstrained_endpoints": 3}), "sdc_check_timing") == "FAIL"
    assert _status(_clean_scorecard(sdc={"loops": 1}), "sdc_check_timing") == "FAIL"
    assert _status(_clean_scorecard(sdc={"passed": True}), "sdc_check_timing") == "PASS"
    assert _status(_clean_scorecard(sdc={"passed": False}), "sdc_check_timing") == "FAIL"
    assert _status(_clean_scorecard(sdc={"applicable": False}), "sdc_check_timing") == "SKIPPED"


def test_gate4_functional_coverage_pass_fail_missing():
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "functional_coverage") == "MISSING"
    assert _status(_clean_scorecard(), "functional_coverage") == "PASS"

    failed_tests = dict(
        passed=True, tests_total=10, tests_passed=9, tests_failed=1, coverage_pct=99.0
    )
    assert _status(_clean_scorecard(verif=failed_tests), "functional_coverage") == "FAIL"

    low_cov = dict(
        passed=True, tests_total=10, tests_passed=10, tests_failed=0, coverage_pct=80.0
    )
    assert _status(_clean_scorecard(verif=low_cov), "functional_coverage") == "FAIL"

    no_cov = dict(passed=True, tests_total=10, tests_passed=10, tests_failed=0)
    assert _status(_clean_scorecard(verif=no_cov), "functional_coverage") == "MISSING"

    sc_high_target = evaluate_signoff(
        metrics=CLEAN_METRICS, verif=CLEAN_EVIDENCE["verif"], coverage_target=99.0
    )
    assert _status(sc_high_target, "functional_coverage") == "FAIL"


def test_gate5_formal_sby_pass_fail_missing():
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "formal_sby") == "MISSING"
    assert _status(_clean_scorecard(), "formal_sby") == "PASS"
    assert _status(_clean_scorecard(formal={"properties": 4, "counterexamples": 1}), "formal_sby") == "FAIL"
    assert _status(_clean_scorecard(formal={"passed": False}), "formal_sby") == "FAIL"
    assert _status(_clean_scorecard(formal={"counterexamples": 0}), "formal_sby") == "MISSING"
    assert _status(_clean_scorecard(formal={"status": "PASS", "failed": 0}), "formal_sby") == "PASS"


def test_gate6_post_route_lec_pass_fail_missing():
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "post_route_lec") == "MISSING"
    assert _status(_clean_scorecard(), "post_route_lec") == "PASS"
    assert _status(_clean_scorecard(lec={"mismatches": 2}), "post_route_lec") == "FAIL"
    assert _status(_clean_scorecard(lec={"passed": False}), "post_route_lec") == "FAIL"
    assert (
        _status(
            _clean_scorecard(lec={"mismatches": 0, "cells_compared": 42}),
            "post_route_lec",
        )
        == "PASS"
    )


def test_gate7_mcmm_timing_pass_fail_missing():
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "mcmm_timing") == "PASS"

    neg_setup = dict(
        CLEAN_METRICS,
        **{
            "timing__setup__ws__corner:nom_ss_100C_1v60": -0.4,
            "timing__setup_vio__count__corner:nom_ss_100C_1v60": 3,
        },
    )
    assert _status(_clean_scorecard(metrics=neg_setup), "mcmm_timing") == "FAIL"

    neg_hold = dict(
        CLEAN_METRICS,
        **{"timing__hold__ws__corner:nom_ff_n40C_1v95": -0.02},
    )
    assert _status(_clean_scorecard(metrics=neg_hold), "mcmm_timing") == "FAIL"

    vio_count = dict(
        CLEAN_METRICS,
        **{"timing__setup_vio__count__corner:nom_tt_025C_1v80": 1},
    )
    assert _status(_clean_scorecard(metrics=vio_count), "mcmm_timing") == "FAIL"

    setup_only = dict(
        CLEAN_METRICS,
        **{
            "timing__hold__ws": None,
            "timing__hold__wns": None,
            "timing__hold__ws__corner:nom_tt_025C_1v80": None,
            "timing__hold__wns__corner:nom_tt_025C_1v80": None,
            "timing__hold__ws__corner:max_ss_100C_1v60": None,
        },
    )
    assert _status(_clean_scorecard(metrics=setup_only), "mcmm_timing") == "MISSING"

    untimed = {k: v for k, v in CLEAN_METRICS.items() if "timing__" not in k}
    sc = evaluate_signoff(metrics=untimed)
    assert _status(sc, "mcmm_timing") == "MISSING"

    # STA report can supply or fail the timing gate independently.
    violating_sta = """
Startpoint: reg_a (rising edge-triggered flip-flop clocked by clk)
Endpoint: reg_b (rising edge-triggered flip-flop clocked by clk)
  0.00   0.00   clock clk (rise edge)
  10.00  10.00  clock clk (rise edge)
  9.88          data arrival time
  -0.12         slack (VIOLATED)
"""
    sc_sta_fail = evaluate_signoff(metrics=untimed, sta_report=violating_sta, **{
        k: v for k, v in CLEAN_EVIDENCE.items() if k != "sdc"
    })
    assert _status(sc_sta_fail, "mcmm_timing") == "FAIL"


def test_gate8_drv_signoff_pass_fail_missing():
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "drv_signoff") == "PASS"

    slew = dict(CLEAN_METRICS, design__max_slew_violation__count=10)
    assert _status(_clean_scorecard(metrics=slew), "drv_signoff") == "FAIL"

    cap = dict(CLEAN_METRICS, design__max_cap_violation__count=2)
    assert _status(_clean_scorecard(metrics=cap), "drv_signoff") == "FAIL"

    fanout = dict(CLEAN_METRICS, design__max_fanout_violation__count=1)
    assert _status(_clean_scorecard(metrics=fanout), "drv_signoff") == "FAIL"

    partial = dict(
        CLEAN_METRICS,
        **{"design__max_cap_violation__count": None, "design__max_fanout_violation__count": None},
    )
    assert _status(_clean_scorecard(metrics=partial), "drv_signoff") == "MISSING"

    no_drv = {
        k: v
        for k, v in CLEAN_METRICS.items()
        if "max_slew" not in k and "max_cap" not in k and "max_fanout" not in k
    }
    assert _status(evaluate_signoff(metrics=no_drv), "drv_signoff") == "MISSING"
    sc = evaluate_signoff(
        metrics=no_drv,
        drv={"max_slew_violations": 0, "max_cap_violations": 0, "max_fanout_violations": 0},
    )
    assert _status(sc, "drv_signoff") == "PASS"
    sc_fail = evaluate_signoff(metrics=no_drv, drv={"max_slew_violations": 5, "passed": True})
    assert _status(sc_fail, "drv_signoff") == "FAIL"


def test_gate9_si_crosstalk_pass_fail_skipped_missing():
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "si_crosstalk") == "MISSING"
    assert _status(_clean_scorecard(), "si_crosstalk") == "PASS"
    assert _status(_clean_scorecard(si={"glitch_violations": 2}), "si_crosstalk") == "FAIL"
    assert _status(_clean_scorecard(si={"delta_delay_violations": 1}), "si_crosstalk") == "FAIL"
    assert _status(_clean_scorecard(si={"passed": False}), "si_crosstalk") == "FAIL"
    assert _status(_clean_scorecard(si={"applicable": False}), "si_crosstalk") == "SKIPPED"


def test_gate10_sdf_gls_pass_fail_missing(tmp_path):
    assert _status(evaluate_signoff(metrics=CLEAN_METRICS), "sdf_gls") == "MISSING"
    assert _status(_clean_scorecard(), "sdf_gls") == "PASS"
    assert _status(_clean_scorecard(sdf={"passed": True, "x_prop_failures": 1}), "sdf_gls") == "FAIL"
    assert _status(_clean_scorecard(sdf={"bit_exact": False, "timing_violations": 0}), "sdf_gls") == "FAIL"
    assert _status(_clean_scorecard(sdf={"timing_violations": 2}), "sdf_gls") == "FAIL"
    assert _status(_clean_scorecard(sdf={"timing_violations": 0}), "sdf_gls") == "MISSING"

    # SDF file presence in a run directory is not GLS-run evidence.
    run_dir = tmp_path / "run"
    (run_dir / "final" / "sdf" / "ss").mkdir(parents=True)
    (run_dir / "final" / "sdf" / "ss" / "block_ss.sdf").write_text("(DELAYFILE)\n", encoding="utf-8")
    sc = evaluate_signoff(metrics=CLEAN_METRICS, run_dir=run_dir)
    assert _status(sc, "sdf_gls") == "MISSING"
    assert "SDF file" in _gates(sc)["sdf_gls"]["reason"]


def test_gate11_physical_drc_pass_fail_missing():
    assert _status(_clean_scorecard(), "physical_drc") == "PASS"

    bad_route = dict(CLEAN_METRICS, route__drc_errors=1)
    assert _status(_clean_scorecard(metrics=bad_route), "physical_drc") == "FAIL"

    bad_magic = dict(CLEAN_METRICS, magic__drc_error__count=2)
    assert _status(_clean_scorecard(metrics=bad_magic), "physical_drc") == "FAIL"

    bad_klayout = dict(CLEAN_METRICS, klayout__drc_error__count=1)
    assert _status(_clean_scorecard(metrics=bad_klayout), "physical_drc") == "FAIL"

    bad_xor = dict(CLEAN_METRICS, design__xor_difference__count=1)
    assert _status(_clean_scorecard(metrics=bad_xor), "physical_drc") == "FAIL"

    no_drc = {
        k: v
        for k, v in CLEAN_METRICS.items()
        if "drc" not in k and "xor" not in k and "violations" not in k
    }
    assert _status(evaluate_signoff(metrics=no_drc), "physical_drc") == "MISSING"

    sc = evaluate_signoff(
        metrics=no_drc,
        drc={"route_drc_errors": 0, "magic_drc_errors": 0, "klayout_drc_errors": 0},
    )
    assert _status(sc, "physical_drc") == "PASS"

    route_only = {
        k: v for k, v in no_drc.items()
    }
    route_only["route__drc_errors"] = 0
    assert _status(evaluate_signoff(metrics=route_only), "physical_drc") == "MISSING"


def test_gate12_lvs_antenna_pass_fail_missing():
    assert _status(_clean_scorecard(), "lvs_antenna") == "PASS"

    bad_lvs = dict(CLEAN_METRICS, design__lvs_error__count=2)
    assert _status(_clean_scorecard(metrics=bad_lvs), "lvs_antenna") == "FAIL"

    bad_ant = dict(CLEAN_METRICS, route__antenna_violation__count=1)
    assert _status(_clean_scorecard(metrics=bad_ant), "lvs_antenna") == "FAIL"

    no_lvs = {k: v for k, v in CLEAN_METRICS.items() if "lvs" not in k}
    assert _status(_clean_scorecard(metrics=no_lvs), "lvs_antenna") == "MISSING"

    no_ant = {
        k: v
        for k, v in CLEAN_METRICS.items()
        if "antenna" not in k
    }
    assert _status(_clean_scorecard(metrics=no_ant), "lvs_antenna") == "MISSING"

    sc = evaluate_signoff(
        metrics=CLEAN_METRICS,
        lvs={"errors": 0, "antenna_violations": 0},
    )
    assert _status(sc, "lvs_antenna") == "PASS"


def test_gate13_pdn_ir_drop_pass_fail_skipped_missing():
    assert _status(_clean_scorecard(), "pdn_ir_drop") == "PASS"

    over_budget = dict(CLEAN_METRICS, design_powergrid__drop__worst=0.2)
    assert _status(_clean_scorecard(metrics=over_budget), "pdn_ir_drop") == "FAIL"

    pg_violation = dict(CLEAN_METRICS, design__power_grid_violation__count=1)
    assert _status(_clean_scorecard(metrics=pg_violation), "pdn_ir_drop") == "FAIL"

    disconnected = dict(CLEAN_METRICS, design__disconnected_pin__count=3)
    assert _status(_clean_scorecard(metrics=disconnected), "pdn_ir_drop") == "FAIL"

    no_pg = {
        k: v
        for k, v in CLEAN_METRICS.items()
        if "powergrid" not in k and "power_grid" not in k and "disconnected" not in k
    }
    assert _status(_clean_scorecard(metrics=no_pg), "pdn_ir_drop") == "MISSING"

    # Without any voltage reference the budget cannot be evaluated.
    no_vdd = {
        k: v
        for k, v in no_pg.items()
        if "corner:" not in k
    }
    no_vdd["design_powergrid__drop__worst"] = 0.01
    assert _status(_clean_scorecard(metrics=no_vdd), "pdn_ir_drop") == "MISSING"

    sc = evaluate_signoff(
        metrics=no_vdd,
        ir_drop={"worst_drop_v": 0.01, "budget_v": 0.05, "violations": 0},
    )
    assert _status(sc, "pdn_ir_drop") == "PASS"

    sc_fail = evaluate_signoff(
        metrics=no_pg,
        ir_drop={"worst_drop_v": 0.2, "vdd_v": 1.8, "budget_pct": 3.0, "violations": 0},
    )
    assert _status(sc_fail, "pdn_ir_drop") == "FAIL"

    sc_skip = evaluate_signoff(
        metrics=CLEAN_METRICS, **{**CLEAN_EVIDENCE, "ir_drop": {"applicable": False}}
    )
    assert _status(sc_skip, "pdn_ir_drop") == "SKIPPED"


def test_gate14_dft_mbist_pass_fail_skipped_missing():
    base = evaluate_signoff(
        metrics=CLEAN_METRICS, **{k: v for k, v in CLEAN_EVIDENCE.items() if k != "dft"}
    )
    assert _status(base, "dft_mbist") == "MISSING"
    assert _status(_clean_scorecard(), "dft_mbist") == "PASS"
    assert _status(_clean_scorecard(dft={"applicable": False}), "dft_mbist") == "SKIPPED"
    assert _status(_clean_scorecard(dft={"enabled": False}), "dft_mbist") == "SKIPPED"

    low_cov = {"stuck_at_coverage_pct": 95.0, "mbist_passed": True}
    assert _status(_clean_scorecard(dft=low_cov), "dft_mbist") == "FAIL"

    mbist_fail = {"stuck_at_coverage_pct": 99.0, "mbist_passed": False}
    assert _status(_clean_scorecard(dft=mbist_fail), "dft_mbist") == "FAIL"

    no_mbist = {"stuck_at_coverage_pct": 99.0}
    assert _status(_clean_scorecard(dft=no_mbist), "dft_mbist") == "MISSING"

    no_cov = {"mbist_passed": True}
    assert _status(_clean_scorecard(dft=no_cov), "dft_mbist") == "MISSING"


def test_skip_gates_and_overall_status_distinctions():
    # Metrics-only evaluation: metric-backed gates pass, evidence gates MISSING.
    sc_partial = evaluate_signoff(metrics=CLEAN_METRICS)
    statuses = {g["id"]: g["status"] for g in sc_partial["gates"]}
    assert statuses["rtl_lint"] == "PASS"
    assert statuses["mcmm_timing"] == "PASS"
    assert statuses["drv_signoff"] == "PASS"
    assert statuses["physical_drc"] == "PASS"
    assert statuses["lvs_antenna"] == "PASS"
    assert statuses["pdn_ir_drop"] == "PASS"
    assert statuses["cdc_rdc"] == "MISSING"
    assert sc_partial["summary"]["overall"] == "INCOMPLETE"

    # Explicit skip gates accept ids, numbers and display names.
    skipped = evaluate_signoff(
        metrics=CLEAN_METRICS,
        skip_gates=[
            "cdc_rdc",
            "3",
            "functional_coverage",
            "formal_sby",
            "post_route_lec",
            "si_crosstalk",
            "sdf_gls",
            "dft_mbist",
        ],
    )
    assert skipped["summary"]["skipped"] == 8
    assert skipped["summary"]["pass"] == 6
    assert skipped["summary"]["overall"] == "PASS"
    assert all(
        g["status"] == "SKIPPED"
        for g in skipped["gates"]
        if g["id"] in {"cdc_rdc", "sdc_check_timing", "dft_mbist"}
    )
    assert all(g["reason"] for g in skipped["gates"] if g["status"] == "SKIPPED")

    # FAIL dominates MISSING; overall FAIL when any gate fails.
    partial_skipped = dict(CLEAN_METRICS, design__max_slew_violation__count=10)
    sc_fail = evaluate_signoff(metrics=partial_skipped)
    assert sc_fail["summary"]["overall"] == "FAIL"
    assert sc_fail["summary"]["fail"] >= 1
    assert sc_fail["summary"]["missing"] >= 1

    # One failing evidence gate with everything else clean => FAIL.
    sc_clean_fail = _clean_scorecard(lec={"mismatches": 1})
    assert sc_clean_fail["summary"]["overall"] == "FAIL"


# ---------------------------------------------------------------------------
# measurement_kind declarations
# ---------------------------------------------------------------------------


def test_measurement_kind_declared_everywhere_and_validated():
    sc = _clean_scorecard()
    assert sc["measurement_kind"] in MEASUREMENT_KINDS
    assert sc["metrics21"]["measurement_kind"] in MEASUREMENT_KINDS
    for gate in sc["gates"]:
        assert gate["measurement_kind"] in MEASUREMENT_KINDS

    # Evidence can declare its own measurement kind (e.g. vintage surrogate).
    sc_ev = evaluate_signoff(
        metrics=CLEAN_METRICS,
        formal={"properties": 2, "counterexamples": 0, "measurement_kind": "ml_surrogate"},
    )
    assert _gates(sc_ev)["formal_sby"]["measurement_kind"] == "ml_surrogate"
    assert sc_ev["measurement_kind"] == "post_route_extracted"

    with pytest.raises(ValueError):
        evaluate_signoff(
            metrics=CLEAN_METRICS,
            formal={"properties": 2, "counterexamples": 0, "measurement_kind": "made_up"},
        )

    with pytest.raises(ValueError):
        evaluate_signoff(metrics=CLEAN_METRICS, measurement_kind="made_up")

    # Ad-hoc metrics default to conservative pre_route_estimate.
    sc_pre = evaluate_signoff(metrics={"die_area_um2": 10.0, "wns_ns": 0.5, "hold_wns_ns": 0.1})
    assert sc_pre["measurement_kind"] == "pre_route_estimate"
    assert all(g["measurement_kind"] in MEASUREMENT_KINDS for g in sc_pre["gates"])

    # Invalid declared kind in metrics is rejected.
    with pytest.raises(ValueError):
        evaluate_signoff(metrics={"design__die__area": 1.0, "measurement_kind": "nonsense"})


def test_metrics_absent_evaluates_from_evidence_only():
    sc = evaluate_signoff(
        metrics=None,
        measurement_kind="analytical_proxy",
        cdc={"violations": 0},
        verif={"passed": True, "tests_total": 1, "tests_passed": 1, "coverage_pct": 100.0},
        formal={"properties": 1, "counterexamples": 0},
        lec={"passed": True},
        si={"violations": 0},
        sdf={"passed": True},
        dft={"applicable": False},
        lint={"errors": 0, "warnings": 0, "latches": 0},
        sdc={"errors": 0},
        drv={"max_slew_violations": 0, "max_cap_violations": 0, "max_fanout_violations": 0},
        drc={"route_drc_errors": 0, "magic_drc_errors": 0},
        lvs={"errors": 0, "antenna_violations": 0},
        ir_drop={"passed": True},
    )
    assert sc["measurement_kind"] == "analytical_proxy"
    # No STA/timing evidence anywhere -> gate 7 MISSING, overall INCOMPLETE.
    assert _status(sc, "mcmm_timing") == "MISSING"
    assert sc["summary"]["overall"] == "INCOMPLETE"
    assert sc["metrics21"]["present"] is False


# ---------------------------------------------------------------------------
# Run-dir / log scraping and parser reuse
# ---------------------------------------------------------------------------


def test_parse_checks_report_and_log_scrape_helpers(tmp_path):
    checks_text = """
max slew violation count 4
max fanout violation count 0
max cap violation count 1
===========================================================================
check_setup -verbose -unconstrained_endpoints -multiple_clock -no_clock -no_input_delay -loops -generated_clocks
===========================================================================
"""
    checks = parse_checks_report(checks_text)
    assert checks["max_slew_violations"] == 4
    assert checks["max_cap_violations"] == 1
    assert checks["max_fanout_violations"] == 0
    assert checks["check_setup_present"] is True
    assert checks["check_setup_findings"] == 0

    dirty = checks_text + "Warning: There are 2 unconstrained endpoints.\n"
    assert parse_checks_report(dirty)["check_setup_findings"] == 1

    flow_log = """
Running 'Checker.LintErrors'...
Check for Lint errors clear.
Running 'Checker.LintWarnings'...
Check for Lint warnings clear.
Running 'Checker.TrDRC'...
Check for Routing DRC errors clear.
Running 'Checker.MagicDRC'...
Check for Magic DRC errors clear.
Running 'Checker.LVS'...
Check for LVS errors clear.
"""
    pnr = parse_pnr_summary(flow_log)
    assert pnr["lint_errors"] == 0
    assert pnr["lint_warnings"] == 0
    assert pnr["route_drc_errors"] == 0
    assert pnr["magic_drc_errors"] == 0
    assert pnr["drc_violations"] == 0
    assert pnr["lvs_errors"] == 0

    # Run-dir scrape collects metrics, logs, checks.rpt, SDC check and sdf count.
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    (run_dir / "final" / "metrics.json").write_text(
        json.dumps(CLEAN_METRICS), encoding="utf-8"
    )
    (run_dir / "flow.log").write_text(flow_log, encoding="utf-8")
    checks_dir = run_dir / "55-openroad-stapostpnr" / "nom_tt_025C_1v80"
    checks_dir.mkdir(parents=True)
    (checks_dir / "checks.rpt").write_text(checks_text, encoding="utf-8")
    (run_dir / "final" / "sdf" / "ss").mkdir(parents=True)
    (run_dir / "final" / "sdf" / "ss" / "x.sdf").write_text("(DELAYFILE)\n", encoding="utf-8")

    scraped = scrape_run_dir(run_dir)
    assert scraped["metrics"]["design"] == "clean_block"
    assert scraped["pnr_summary"]["lvs_errors"] == 0
    assert scraped["checks"]["max_slew_violations"] == 4
    assert scraped["sdc"]["errors"] == 0
    assert scraped["sdc"]["corners_checked"] == 1
    assert scraped["sdf_files"] == 1

    sc = evaluate_signoff(metrics=None, run_dir=run_dir)
    assert sc["measurement_kind"] == "post_route_extracted"
    assert _status(sc, "sdc_check_timing") == "PASS"
    # checks.rpt reports 4 slew violations -> DRV gate FAILs.
    assert _status(sc, "drv_signoff") == "FAIL"
    assert _status(sc, "sdf_gls") == "MISSING"
    assert _status(sc, "physical_drc") == "PASS"
    assert _status(sc, "lvs_antenna") == "PASS"

    # Raw log text / file input works through --logs path too.
    log_path = tmp_path / "flow.log"
    log_path.write_text(flow_log, encoding="utf-8")
    sc_logs = evaluate_signoff(metrics=CLEAN_METRICS, logs=[log_path])
    assert _status(sc_logs, "rtl_lint") == "PASS"


# ---------------------------------------------------------------------------
# HTML / console / pnr_report integration
# ---------------------------------------------------------------------------


def test_render_scorecard_html_and_console_summary_xss_safe():
    sc = _clean_scorecard()
    sc["design"] = "</script><script>alert(1)</script>"
    sc["gates"][0]["reason"] = "<b>bad</b>"
    page = render_scorecard_html(sc)
    assert "<!doctype html>" in page.lower()
    assert "http://" not in page and "https://" not in page
    assert "default-src 'none'" in page
    assert "14-Gate Commercial Signoff Checklist" in page
    assert "Measurement Kind" in page
    assert "<script>alert(1)</script>" not in page
    assert "&lt;/script&gt;" in page
    assert "&lt;b&gt;bad&lt;/b&gt;" in page
    embedded = page.split('<script type="application/json" id="scorecard-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == sc

    text = format_console_summary(sc)
    assert "NeonSilicon Commercial Signoff Scorecard" in text
    assert "Overall: PASS" in text
    for _, gate_id, gate_name in GATE_SPECS:
        assert gate_id in text
        assert gate_name in text


def test_pnr_report_renders_embedded_scorecard_section():
    sc = _clean_scorecard(lec={"mismatches": 1})
    bundle = build_report_bundle(pnr_summary={"die_area_um2": 100.0}, scorecard=sc)
    assert bundle["scorecard"] == sc
    page = render_dashboard_html(bundle)
    assert "Commercial Signoff Scorecard (14 Gates)" in page
    assert "Multi-Corner Setup/Hold STA" in page
    assert "post_route_extracted" in page
    embedded = page.split('<script type="application/json" id="report-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == bundle

    # Legacy dashboard without scorecard stays unchanged in structure.
    legacy = build_report_bundle(pnr_summary={"die_area_um2": 100.0})
    assert "scorecard" not in legacy
    assert "Commercial Signoff Scorecard" not in render_dashboard_html(legacy)


# ---------------------------------------------------------------------------
# CLI exit codes and outputs
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_fail_exit_code_and_outputs(tmp_path):
    metrics_path = _write_json(tmp_path / "metrics.json", dict(CLEAN_METRICS, design__max_slew_violation__count=10))
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), str(metrics_path), "--out-dir", str(out_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Overall: FAIL" in proc.stdout
    assert (out_dir / "signoff_scorecard.json").is_file()
    assert (out_dir / "signoff_report.html").is_file()
    sc = json.loads((out_dir / "signoff_scorecard.json").read_text(encoding="utf-8"))
    assert sc["summary"]["overall"] == "FAIL"
    assert sc["measurement_kind"] in MEASUREMENT_KINDS
    assert all(g["measurement_kind"] in MEASUREMENT_KINDS for g in sc["gates"])
    html_text = (out_dir / "signoff_report.html").read_text(encoding="utf-8")
    assert "NeonSilicon" in html_text
    assert "FAIL" in html_text


def test_cli_pass_exit_code_and_incomplete_flags(tmp_path):
    metrics_path = _write_json(tmp_path / "metrics.json", CLEAN_METRICS)
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir()
    flag_map = {
        "cdc": "--cdc",
        "sdc": "--sdc",
        "verif": "--verif",
        "formal": "--formal",
        "lec": "--lec",
        "si": "--si",
        "sdf": "--sdf",
        "dft": "--dft",
    }
    cmd = [sys.executable, str(CLI_SCRIPT), str(metrics_path)]
    for key, flag in flag_map.items():
        path = _write_json(ev_dir / f"{key}.json", CLEAN_EVIDENCE[key])
        cmd += [flag, str(path)]
    out_dir = tmp_path / "pass_out"
    cmd += ["--out-dir", str(out_dir), "--design", "cli_clean"]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Overall: PASS" in proc.stdout
    sc = json.loads((out_dir / "signoff_scorecard.json").read_text(encoding="utf-8"))
    assert sc["summary"]["overall"] == "PASS"
    assert sc["summary"]["pass"] == 14
    assert sc["design"] == "cli_clean"

    # Metrics-only (no evidence) => INCOMPLETE exits 0 by default, 1 with flag.
    incomplete_dir = tmp_path / "inc_out"
    proc_inc = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), str(metrics_path), "--out-dir", str(incomplete_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_inc.returncode == 0, proc_inc.stdout + proc_inc.stderr
    assert "Overall: INCOMPLETE" in proc_inc.stdout
    proc_inc2 = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            str(metrics_path),
            "--out-dir",
            str(tmp_path / "inc_out2"),
            "--fail-on-incomplete",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_inc2.returncode == 1


def test_cli_skip_gates_and_malformed_metrics(tmp_path):
    metrics_path = _write_json(tmp_path / "metrics.json", CLEAN_METRICS)
    skip = "cdc_rdc,3,functional_coverage,formal_sby,post_route_lec,si_crosstalk,sdf_gls,dft_mbist"
    out_dir = tmp_path / "skip_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            str(metrics_path),
            "--skip-gates",
            skip,
            "--out-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    sc = json.loads((out_dir / "signoff_scorecard.json").read_text(encoding="utf-8"))
    assert sc["summary"]["overall"] == "PASS"
    assert sc["summary"]["skipped"] == 8

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), str(bad_path), "--out-dir", str(tmp_path / "bad_out")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert proc_bad.stderr.strip()
    assert not (tmp_path / "bad_out" / "signoff_scorecard.json").exists()


def test_cli_real_librelane_metrics_end_to_end(tmp_path):
    real = REPO_ROOT / "asic" / "e2m1_mul" / "runs" / "latest" / "final" / "metrics.json"
    if not real.exists():
        pytest.skip("real LibreLane metrics fixture not present")
    out_dir = tmp_path / "real_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            str(real),
            "--out-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Overall: FAIL" in proc.stdout
    sc = json.loads((out_dir / "signoff_scorecard.json").read_text(encoding="utf-8"))
    assert sc["measurement_kind"] == "post_route_extracted"
    gates = _gates(sc)
    assert gates["mcmm_timing"]["status"] == "FAIL"
    assert gates["drv_signoff"]["status"] == "FAIL"
    assert gates["physical_drc"]["status"] == "PASS"
    assert gates["lvs_antenna"]["status"] == "PASS"
    assert gates["cdc_rdc"]["status"] == "MISSING"
    assert sc["summary"]["overall"] == "FAIL"
    assert (out_dir / "signoff_report.html").is_file()


# ---------------------------------------------------------------------------
# neon_flow integration
# ---------------------------------------------------------------------------


def test_flow_writes_signoff_scorecard_without_breaking_summary(tmp_path):
    from tools.neon_flow import run_flow

    out_dir = tmp_path / "flow_signoff"
    summary = run_flow(
        design="neon_signoff_flow",
        pdk="asap7",
        streams=8,
        context=256,
        clock_ghz=1.0,
        memory="sram",
        out_dir=out_dir,
        num_macros=4,
        macro_depth=256,
        macro_width=64,
        trace_steps=2,
        trace_layers=2,
        enable_signoff=True,
    )
    artifacts = summary["artifacts"]
    assert Path(artifacts["signoff_scorecard_json"]).is_file()
    assert Path(artifacts["signoff_report_html"]).is_file()
    signoff = summary["signoff_summary"]
    # Flow artifacts are pre-route estimates: no extracted signoff evidence.
    assert signoff["measurement_kind"] == "pre_route_estimate"
    assert signoff["overall"] == "INCOMPLETE"
    assert signoff["missing"] == 14
    assert signoff["pass"] == 0
    assert signoff["fail"] == 0
    assert len(signoff["gates"]) == 14

    sc = json.loads(Path(artifacts["signoff_scorecard_json"]).read_text(encoding="utf-8"))
    assert sc["measurement_kind"] == "pre_route_estimate"
    assert all(g["measurement_kind"] == "pre_route_estimate" for g in sc["gates"])
    assert all(g["status"] == "MISSING" for g in sc["gates"])

    bundle = json.loads(Path(artifacts["bundle_json"]).read_text(encoding="utf-8"))
    assert bundle["scorecard"] == sc
    dashboard = Path(artifacts["dashboard_html"]).read_text(encoding="utf-8")
    assert "Commercial Signoff Scorecard (14 Gates)" in dashboard

    on_disk = json.loads(Path(artifacts["flow_summary_json"]).read_text(encoding="utf-8"))
    assert on_disk == summary
