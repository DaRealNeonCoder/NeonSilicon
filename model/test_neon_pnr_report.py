"""Unit and end-to-end CLI tests for tools/neon_pnr_report.py (Rank 4 + Rank 11)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.neon_pnr_report import (
    analyze_bottlenecks,
    build_report_bundle,
    parse_librelane_metrics,
    parse_pnr_summary,
    parse_sta_report,
    render_dashboard_html,
)
from tools.neon_sim import simulate


SAMPLE_STA_VIOLATED = """
wns -0.12
tns -1.45

Startpoint: u_tile/u_mac/reg_a (rising edge-triggered flip-flop clocked by clk)
Endpoint: u_tile/u_mac/reg_acc (rising edge-triggered flip-flop clocked by clk)
Path Group: clk
Path Type: max

  0.00   0.00   clock clk (rise edge)
  1.15   1.15   u_tile/u_mac/reg_a/Q
  9.85   9.85   u_tile/u_mac/reg_acc/D
 10.00  10.00   clock clk (rise edge)
  9.73          data required time
 -9.85          data arrival time
-----------------------------------------
 -0.12          slack (VIOLATED)

Startpoint: u_tile/reg_b (rising edge-triggered flip-flop clocked by clk)
Endpoint: u_tile/reg_c (rising edge-triggered flip-flop clocked by clk)
 10.00  10.00   clock clk (rise edge)
  0.45          slack (MET)
"""


def test_parse_sta_report_violated_and_fmax():
    parsed = parse_sta_report(SAMPLE_STA_VIOLATED)
    assert parsed["wns_ns"] == pytest.approx(-0.12)
    assert parsed["tns_ns"] == pytest.approx(-1.45)
    assert parsed["clock_period_ns"] == pytest.approx(10.0)
    assert parsed["fmax_mhz"] == pytest.approx(1000.0 / 10.12, rel=1e-4)
    cp = parsed["critical_path"]
    assert cp is not None
    assert cp["startpoint"] == "u_tile/u_mac/reg_a"
    assert cp["endpoint"] == "u_tile/u_mac/reg_acc"
    assert cp["slack_ns"] == pytest.approx(-0.12)
    assert cp["status"] == "VIOLATED"


def test_parse_sta_report_met_and_librelane_headers():
    met_sta = """
Clock: clk
Period: 20.000000
Startpoint: _100_ (rising edge-triggered flip-flop clocked by clk)
Endpoint: _200_ (rising edge-triggered flip-flop clocked by clk)
  2.500 slack (MET)
"""
    parsed = parse_sta_report(met_sta)
    assert parsed["wns_ns"] == pytest.approx(0.0)
    assert parsed["clock_period_ns"] == pytest.approx(20.0)
    assert parsed["fmax_mhz"] == pytest.approx(1000.0 / 17.5, rel=1e-4)
    assert parsed["critical_path"]["status"] == "MET"

    librelane_rpt = """
===========================================================================
Worst Negative Slack (Setup)
============================================================================
max_ss_100C_1v60: -2.5468

===========================================================================
Total Negative Slack (Setup)
============================================================================
max_ss_100C_1v60: -210.1214
"""
    ll = parse_sta_report(librelane_rpt)
    assert ll["wns_ns"] == pytest.approx(-2.5468)
    assert ll["tns_ns"] == pytest.approx(-210.1214)
    assert ll["critical_path"] is None


def test_parse_sta_report_empty():
    parsed = parse_sta_report("")
    assert parsed == {
        "wns_ns": None,
        "tns_ns": None,
        "clock_period_ns": None,
        "fmax_mhz": None,
        "critical_path": None,
    }


def test_parse_librelane_metrics_and_real_fixture():
    sample = {
        "design__instance__count__stdcell": 14211,
        "design__instance__area__stdcell": 86336.6,
        "design__die__area": 142799.0,
        "design__core__area": 129649.0,
        "design__instance__utilization__stdcell": 0.665924,
        "route__drc_errors": 1,
        "magic__drc_error__count": 2,
        "klayout__drc_error__count": 0,
        "design__lvs_error__count": 0,
        "antenna__violating__nets": 3,
        "antenna__violating__pins": 2,
        "timing__setup__wns": -2.5468,
        "timing__setup__tns": -210.12,
        "power__total": 0.0138,
    }
    res = parse_librelane_metrics(sample)
    assert res["cell_count"] == 14211
    assert res["stdcell_area_um2"] == pytest.approx(86336.6)
    assert res["die_area_um2"] == pytest.approx(142799.0)
    assert res["utilization_pct"] == pytest.approx(66.5924)
    assert res["drc_violations"] == 3
    assert res["lvs_errors"] == 0
    assert res["antenna_violations"] == 3
    assert res["wns_ns"] == pytest.approx(-2.5468)
    assert res["tns_ns"] == pytest.approx(-210.12)
    assert res["power_total_w"] == pytest.approx(0.0138)

    real_metrics = (
        Path(__file__).resolve().parents[1]
        / "asic"
        / "rmsnorm_lut"
        / "runs"
        / "v1_sky130"
        / "final"
        / "metrics.json"
    )
    if real_metrics.exists():
        real_data = json.loads(real_metrics.read_text(encoding="utf-8"))
        real_res = parse_librelane_metrics(real_data)
        assert real_res["cell_count"] == 14211
        assert real_res["drc_violations"] == 0
        assert real_res["lvs_errors"] == 0
        assert real_res["wns_ns"] < 0.0


def test_parse_pnr_summary_logs_and_json_string():
    log_text = """
=== LibreLane Signoff Summary ===
Die area (um^2)       : 142799
Stdcell area (um^2)   : 86336.6
Stdcell util (%)      : 0.665924
Stdcell count         : 14211
Route DRC errors      : 0
Magic DRC errors      : 2
KLayout DRC errors    : 1
LVS errors            : 4
Antenna net/pin vio   : 1 / 3
"""
    res = parse_pnr_summary(log_text)
    assert res["cell_count"] == 14211
    assert res["stdcell_area_um2"] == pytest.approx(86336.6)
    assert res["die_area_um2"] == pytest.approx(142799.0)
    assert res["utilization_pct"] == pytest.approx(66.5924)
    assert res["drc_violations"] == 3
    assert res["lvs_errors"] == 4
    assert res["antenna_violations"] == 3

    openroad_area = "Design area 54321.5 u^2 72.5% utilization.\nNumber of cells: 8900\nDRC violations: 0\nLVS errors: 0\nAntenna violations: 0\n"
    res2 = parse_pnr_summary(openroad_area)
    assert res2["stdcell_area_um2"] == pytest.approx(54321.5)
    assert res2["utilization_pct"] == pytest.approx(72.5)
    assert res2["cell_count"] == 8900
    assert res2["drc_violations"] == 0
    assert res2["lvs_errors"] == 0
    assert res2["antenna_violations"] == 0

    json_str = json.dumps({"design__instance__count__stdcell": 500, "design__die__area": 1000.0})
    assert parse_pnr_summary(json_str)["cell_count"] == 500


def test_analyze_bottlenecks_thresholds_and_ranking():
    # Clean baseline right at boundary thresholds should produce no findings.
    clean_pnr = {
        "wns_ns": 0.0,
        "hold_wns_ns": 0.05,
        "drc_violations": 0,
        "lvs_errors": 0,
        "antenna_violations": 0,
        "utilization_pct": 85.0,
    }
    clean_sim = {
        "total_cycles": 1000,
        "compute_cycles": 450,
        "weight_stall_cycles": 200,      # exactly 20% (>20% triggers)
        "multicast_stall_cycles": 0,
        "kv_stall_cycles": 100,          # exactly 10% (>10% triggers)
        "expert_imbalance_cycles": 250,  # exactly 25% (>25% triggers)
    }
    clean_power = {"thermal_throttled": False, "tj_c": 82.0, "tj_max_c": 105.0, "total_power_w": 90.0, "tdp_w": 100.0}
    assert analyze_bottlenecks(pnr=clean_pnr, sim=clean_sim, power=clean_power) == []

    # Trigger all categories and verify ranking & actionable output.
    bad_pnr = {
        "wns_ns": -0.35,
        "drc_violations": 5,
        "lvs_errors": 2,
        "antenna_violations": 4,
        "utilization_pct": 91.0,
        "critical_path": {"startpoint": "reg_a", "endpoint": "reg_b", "slack_ns": -0.35},
    }
    bad_sim = {
        "total_cycles": 1000,
        "compute_cycles": 200,
        "weight_stall_cycles": 280,      # 28%
        "multicast_stall_cycles": 180,   # 18%
        "kv_stall_cycles": 140,          # 14%
        "expert_imbalance_cycles": 310,  # 31%
    }
    bad_power = {"thermal_throttled": True, "tj_c": 112.0, "tj_max_c": 105.0}

    findings = analyze_bottlenecks(pnr=bad_pnr, sim=bad_sim, power=bad_power)
    ids = [f["id"] for f in findings]
    assert [f["rank"] for f in findings] == list(range(1, len(findings) + 1))
    assert set(ids) == {
        "lvs_errors",
        "drc_violations",
        "timing_violation",
        "thermal_throttled",
        "antenna_violations",
        "expert_imbalance",
        "weight_stall",
        "kv_stall",
        "multicast_stall",
        "high_utilization",
    }
    # Critical signoff/timing/thermal must outrank architectural/physical medium items.
    assert findings[0]["severity"] == "critical"
    assert all(f["recommendation"] and f["metric"] for f in findings)


def test_render_dashboard_html_offline_dark_and_xss_safe():
    sta = parse_sta_report(SAMPLE_STA_VIOLATED)
    pnr_sum = parse_librelane_metrics(
        {
            "design__instance__count__stdcell": 12000,
            "design__instance__area__stdcell": 60000.0,
            "design__die__area": 100000.0,
            "design__instance__utilization__stdcell": 0.72,
            "route__drc_errors": 2,
            "design__lvs_error__count": 0,
            "route__antenna_violation__count": 1,
        }
    )
    sta["critical_path"]["startpoint"] = "</script><script>alert(1)</script>"
    sim = simulate(streams=64, context_len=512, memory_type="hbm", expert_skew=1.2, seed=42).to_dict()
    power = {
        "total_power_w": 118.4,
        "tdp_w": 110.0,
        "energy_per_token_mj": 4.25,
        "tj_c": 108.5,
        "tj_max_c": 105.0,
        "sustained_clock_ghz": 1.15,
        "thermal_throttled": True,
    }
    bundle = build_report_bundle(sta=sta, pnr_summary=pnr_sum, sim=sim, power=power)
    page = render_dashboard_html(bundle)

    assert "<!doctype html>" in page.lower()
    assert "http://" not in page and "https://" not in page
    assert "default-src 'none'" in page
    assert "Physical Signoff" in page
    assert "Cycle Breakdown" in page
    assert "Power &amp; Thermal" in page
    assert "Ranked Bottlenecks" in page
    assert 'class="stacked-bar"' in page
    assert "THROTTLED" in page
    assert "<script>alert(1)</script>" not in page
    assert "&lt;/script&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in page

    embedded = page.split('<script type="application/json" id="report-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == bundle

    # Empty bundle renders cleanly without crashing.
    empty_html = render_dashboard_html({"pnr": None, "sim": None, "power": None})
    assert "No PnR or STA report loaded." in empty_html
    assert "No bottlenecks detected" in empty_html


def test_cli_end_to_end(tmp_path):
    sta_path = tmp_path / "sta.rpt"
    sta_path.write_text(SAMPLE_STA_VIOLATED, encoding="utf-8")

    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "design__instance__count__stdcell": 9500,
                "design__instance__area__stdcell": 42000.0,
                "design__die__area": 70000.0,
                "design__instance__utilization__stdcell": 0.65,
                "route__drc_errors": 0,
                "design__lvs_error__count": 0,
                "antenna__violating__nets": 0,
            }
        ),
        encoding="utf-8",
    )

    sim_path = tmp_path / "sim.json"
    sim_dict = simulate(streams=64, context_len=1024, memory_type="hbm", expert_skew=1.5, seed=42).to_dict()
    sim_path.write_text(json.dumps(sim_dict), encoding="utf-8")

    power_path = tmp_path / "power.json"
    power_dict = {
        "total_power_w": 95.2,
        "tdp_w": 120.0,
        "energy_per_token_mj": 2.1,
        "tj_c": 106.0,
        "tj_max_c": 105.0,
        "sustained_clock_ghz": 1.2,
        "thermal_throttled": True,
    }
    power_path.write_text(json.dumps(power_dict), encoding="utf-8")

    out_json = tmp_path / "out" / "report.json"
    out_html = tmp_path / "out" / "dashboard.html"

    script = Path(__file__).resolve().parents[1] / "tools" / "neon_pnr_report.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--sta",
            str(sta_path),
            "--metrics",
            str(metrics_path),
            "--sim-json",
            str(sim_path),
            "--power-json",
            str(power_path),
            "--json",
            str(out_json),
            "--html",
            str(out_html),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NeonSilicon PnR & Bottleneck Report" in proc.stdout

    bundle = json.loads(out_json.read_text(encoding="utf-8"))
    assert bundle["pnr"]["cell_count"] == 9500
    assert bundle["pnr"]["wns_ns"] == pytest.approx(-0.12)
    assert bundle["sim"]["total_cycles"] == sim_dict["total_cycles"]
    assert bundle["power"]["thermal_throttled"] is True
    ids = {b["id"] for b in bundle["bottlenecks"]}
    assert "timing_violation" in ids
    assert "thermal_throttled" in ids

    html_text = out_html.read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert "u_tile/u_mac/reg_a" in html_text
