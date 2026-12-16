"""Unit, CLI, and live OpenROAD tests for tools/neon_openroad_tile.py."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools.neon_openroad_tile import find_openroad, run_tile_pnr


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_openroad_tile.py"


def _assert_balanced_braces(text: str) -> None:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "Unmatched closing brace in Tcl script"
    assert depth == 0, "Unclosed opening brace in Tcl script"


@pytest.mark.parametrize(
    "pdk,num_macros,depth,width,compute_area,period_ns",
    [
        ("asap7", 4, 256, 64, 4000.0, 1.25),
        ("sky130", 8, 512, 64, 200000.0, 10.0),
    ],
)
def test_dry_run_generation_asap7_and_sky130(
    tmp_path: Path,
    pdk: str,
    num_macros: int,
    depth: int,
    width: int,
    compute_area: float,
    period_ns: float,
) -> None:
    out_dir = tmp_path / f"tile_{pdk}"
    design = f"neongrid_tile_{pdk}"
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--design",
        design,
        "--pdk",
        pdk,
        "--num-macros",
        str(num_macros),
        "--macro-depth",
        str(depth),
        "--macro-width",
        str(width),
        "--compute-area-um2",
        str(compute_area),
        "--clock-period-ns",
        str(period_ns),
        "--out-dir",
        str(out_dir),
        "--dry-run",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stdout_manifest = json.loads(proc.stdout)

    manifest_path = out_dir / "tile_pnr_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == stdout_manifest

    assert manifest["model_kind"] == "openroad_tile_pnr"
    assert manifest["design"] == design
    assert manifest["pdk"] == pdk
    assert manifest["num_macros"] == num_macros
    assert manifest["macro_depth"] == depth
    assert manifest["macro_width"] == width
    assert manifest["compute_area_um2"] == pytest.approx(compute_area)
    assert manifest["clock_period_ns"] == pytest.approx(period_ns)
    assert manifest["dry_run"] is True
    assert manifest["openroad_views_ok"] is None
    assert manifest["openroad_status"] == "dry_run"
    assert manifest["floorplan"]["overlap_count"] == 0

    macro_name = manifest["macro_name"]
    for key in (
        "lef",
        "lib",
        "sv",
        "sram_macro_json",
        "place_macros_tcl",
        "floorplan_json",
        "stub_verilog",
        "tile_sdc",
        "run_tile_pnr_tcl",
        "check_views_tcl",
        "pnr_report_bundle_json",
        "pnr_dashboard_html",
        "manifest_json",
    ):
        artifact_path = Path(manifest["artifacts"][key])
        assert artifact_path.is_file(), f"Missing artifact {key}: {artifact_path}"

    # Verify SDC syntax and clock period
    sdc_text = (out_dir / "tile.sdc").read_text(encoding="utf-8")
    assert "set_units -time ns" in sdc_text
    assert f"create_clock -name clk -period {period_ns:g} [get_ports clk]" in sdc_text
    assert "set_input_delay -clock clk" in sdc_text
    assert "set_output_delay -clock clk" in sdc_text
    assert "set_input_transition" in sdc_text
    assert "set_load" in sdc_text

    # Verify OpenROAD PnR driver Tcl syntax and required flow commands
    pnr_tcl = (out_dir / "run_tile_pnr.tcl").read_text(encoding="utf-8")
    _assert_balanced_braces(pnr_tcl)
    assert f'set design "{design}"' in pnr_tcl
    assert pnr_tcl.count("read_lef ") >= 3
    assert pnr_tcl.count("read_liberty ") >= 2
    assert f"{macro_name}.lef" in pnr_tcl
    assert f"{macro_name}.lib" in pnr_tcl
    assert "read_verilog " in pnr_tcl
    assert "link_design $design" in pnr_tcl
    assert "place_macros.tcl" in pnr_tcl
    assert "read_sdc " in pnr_tcl
    assert f"create_clock -name clk -period {period_ns:g}" in pnr_tcl
    for required_cmd in (
        "global_placement",
        "detailed_placement",
        "global_route",
        "detailed_route",
        "report_wns",
        "report_tns",
        "report_checks",
        "report_design_area",
    ):
        assert required_cmd in pnr_tcl, f"Missing {required_cmd} in run_tile_pnr.tcl"

    # Verify view-check Tcl syntax
    check_tcl = (out_dir / "check_views.tcl").read_text(encoding="utf-8")
    _assert_balanced_braces(check_tcl)
    assert f"{macro_name}.lef" in check_tcl
    assert f"{macro_name}.lib" in check_tcl
    assert "read_lef " in check_tcl
    assert "read_liberty " in check_tcl
    assert 'puts "NEON_VIEWS_OK"' in check_tcl

    # Verify stub Verilog matches place_macros.tcl instance names
    stub_v = (out_dir / f"{design}_stub.v").read_text(encoding="utf-8")
    place_tcl = (out_dir / "place_macros.tcl").read_text(encoding="utf-8")
    placed_insts = re.findall(r"place_macro\s+-macro_name\s+(\S+)", place_tcl)
    assert len(placed_insts) == num_macros
    for inst in placed_insts:
        assert f"{macro_name} {inst} (" in stub_v


def test_dual_port_and_report_bundling(tmp_path: Path) -> None:
    sta_rpt = tmp_path / "sta.rpt"
    sta_rpt.write_text(
        """
wns -0.25
tns -1.80
Startpoint: u_ctrl/reg_a (rising edge-triggered flip-flop clocked by clk)
Endpoint: u_sram_0/addr_in[0] (rising edge-triggered flip-flop clocked by clk)
  0.00   0.00   clock clk (rise edge)
  2.00   2.00   clock clk (rise edge)
 -0.25          slack (VIOLATED)
""",
        encoding="utf-8",
    )
    pnr_log = tmp_path / "pnr.log"
    pnr_log.write_text(
        "Stdcell count: 4200\nDRC violations: 0\nLVS errors: 0\nAntenna violations: 0\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "dual_port"
    manifest = run_tile_pnr(
        design="kv_tile",
        pdk="asap7",
        num_macros=2,
        macro_depth=128,
        macro_width=32,
        compute_area_um2=1800.0,
        clock_period_ns=2.0,
        out_dir=out_dir,
        dry_run=True,
        ports=2,
        sta_report_path=sta_rpt,
        pnr_log_path=pnr_log,
    )

    sdc_text = (out_dir / "tile.sdc").read_text(encoding="utf-8")
    assert "create_clock -name clk_b -period 2 [get_ports clk_b]" in sdc_text

    stub_v = (out_dir / "kv_tile_stub.v").read_text(encoding="utf-8")
    assert "input clk_b" in stub_v
    assert ".rd_b_out(rd_b_out_1)" in stub_v

    bundle = manifest["pnr_report"]
    assert bundle["pnr"]["cell_count"] == 4200
    assert bundle["pnr"]["wns_ns"] == pytest.approx(-0.25)
    assert bundle["pnr"]["drc_violations"] == 0
    assert any(b["id"] == "timing_violation" for b in bundle["bottlenecks"])
    assert (out_dir / "pnr_dashboard.html").is_file()


def test_missing_openroad_records_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROAD", "")
    out_dir = tmp_path / "no_openroad"
    manifest = run_tile_pnr(
        design="tile_no_or",
        pdk="asap7",
        num_macros=2,
        macro_depth=64,
        macro_width=32,
        compute_area_um2=1000.0,
        clock_period_ns=1.5,
        out_dir=out_dir,
        dry_run=False,
    )
    assert manifest["dry_run"] is False
    assert manifest["openroad_available"] is False
    assert manifest["openroad_views_ok"] is None
    assert manifest["openroad_status"] == "not_found"


def test_openroad_failure_records_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tools.neon_openroad_tile.find_openroad", lambda: "/fake/openroad")

    class _FakeProc:
        returncode = 1
        stdout = ""
        stderr = "[ERROR ORD-0001] simulated failure"

    monkeypatch.setattr("tools.neon_openroad_tile.subprocess.run", lambda *a, **kw: _FakeProc())
    out_dir = tmp_path / "fail_openroad"
    manifest = run_tile_pnr(
        design="tile_fail_or",
        pdk="sky130",
        num_macros=2,
        macro_depth=64,
        macro_width=32,
        compute_area_um2=50000.0,
        clock_period_ns=10.0,
        out_dir=out_dir,
        dry_run=False,
    )
    assert manifest["openroad_available"] is True
    assert manifest["openroad_views_ok"] is False
    assert manifest["openroad_status"] == "failed"
    assert manifest["openroad_returncode"] == 1
    assert (out_dir / "check_views.log").is_file()


def test_invalid_inputs_rejected(tmp_path: Path) -> None:
    base = dict(
        design="good_tile",
        pdk="asap7",
        num_macros=4,
        macro_depth=128,
        macro_width=64,
        compute_area_um2=2000.0,
        clock_period_ns=1.5,
        out_dir=tmp_path / "bad",
        dry_run=True,
    )
    for bad_kwargs in (
        {"design": "1bad"},
        {"pdk": "gf180"},
        {"num_macros": 0},
        {"macro_depth": 0},
        {"macro_width": -8},
        {"compute_area_um2": 0.0},
        {"clock_period_ns": -1.0},
        {"ports": 3},
    ):
        with pytest.raises(ValueError):
            run_tile_pnr(**{**base, **bad_kwargs})


@pytest.mark.skipif(find_openroad() is None, reason="OpenROAD binary not installed in environment")
@pytest.mark.parametrize(
    "pdk,compute_area,period_ns",
    [
        ("asap7", 4000.0, 1.5),
        ("sky130", 180000.0, 10.0),
    ],
)
def test_live_openroad_view_load_verification(
    tmp_path: Path,
    pdk: str,
    compute_area: float,
    period_ns: float,
) -> None:
    out_dir = tmp_path / f"live_{pdk}"
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--design",
        f"live_tile_{pdk}",
        "--pdk",
        pdk,
        "--num-macros",
        "4",
        "--macro-depth",
        "256",
        "--macro-width",
        "64",
        "--compute-area-um2",
        str(compute_area),
        "--clock-period-ns",
        str(period_ns),
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    manifest = json.loads(proc.stdout)

    assert manifest["dry_run"] is False
    assert manifest["openroad_available"] is True
    assert manifest["openroad_views_ok"] is True
    assert manifest["openroad_status"] == "passed"
    assert manifest["openroad_returncode"] == 0

    log_text = (out_dir / "check_views.log").read_text(encoding="utf-8")
    assert "NEON_VIEWS_OK" in log_text
    assert "created 1 library cells" in log_text


@pytest.mark.parametrize("pdk", ["asap7", "sky130"])
def test_v2_tcl_and_metrics21_emission(tmp_path: Path, pdk: str) -> None:
    out_dir = tmp_path / f"v2_{pdk}"
    manifest = run_tile_pnr(
        design=f"v2_tile_{pdk}",
        pdk=pdk,
        num_macros=4,
        macro_depth=256,
        macro_width=64,
        compute_area_um2=4000.0 if pdk == "asap7" else 180000.0,
        clock_period_ns=1.5 if pdk == "asap7" else 10.0,
        out_dir=out_dir,
        dry_run=True,
    )

    assert manifest["measurement_kind"] == "pre_route_estimate"
    metrics_path = Path(manifest["artifacts"]["metrics_json"])
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["metrics_version"] == "METRICS2.1"
    assert metrics["measurement_kind"] == "pre_route_estimate"
    assert metrics["design__name"] == f"v2_tile_{pdk}"
    assert metrics["design__pdk"] == pdk
    assert metrics["design__die__area"] > 0
    assert metrics["floorplan__overlap_count"] == 0

    pnr_tcl = (out_dir / "run_tile_pnr.tcl").read_text(encoding="utf-8")
    _assert_balanced_braces(pnr_tcl)
    for cmd in (
        "pdngen",
        "repair_timing -setup -hold",
        "extract_parasitics",
        "write_spef",
        "write_abstract_lef",
        "write_timing_model",
        "write_verilog",
    ):
        assert cmd in pnr_tcl, f"Missing v2 command {cmd!r} in run_tile_pnr.tcl"
    # Post-CTS and post-GRT repair_timing -setup -hold must both appear
    assert pnr_tcl.count("repair_timing -setup -hold") >= 2

