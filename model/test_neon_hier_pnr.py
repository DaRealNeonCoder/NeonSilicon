"""Unit, CLI, and live OpenROAD tests for tools/neon_hier_pnr.py (Phase C2)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.neon_hier_pnr import (
    BLOCK_PRESETS,
    LeafBlockSpec,
    SramSpec,
    parse_lef_macro_summary,
    parse_lib_macro_summary,
    parse_openroad_log_metrics,
    resolve_openroad_command,
    run_hierarchical_pnr,
    spec_from_preset,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_hier_pnr.py"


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
    "preset,pdk",
    [
        ("mxdot_gemm_tile", "asap7"),
        ("gpt_oss_vec_simd", "asap7"),
        ("e2m1_mul_asic", "sky130"),
        ("vec_add_fp32", "sky130"),
    ],
)
def test_dry_run_hierarchy_generation_for_presets(
    tmp_path: Path,
    preset: str,
    pdk: str,
) -> None:
    out_dir = tmp_path / f"hier_{preset}_{pdk}"
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--preset",
        preset,
        "--pdk",
        pdk,
        "--num-instances",
        "2",
        "--sram-depth",
        "256",
        "--sram-width",
        "64",
        "--sram-count",
        "2",
        "--out-dir",
        str(out_dir),
        "--dry-run",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    report = json.loads(proc.stdout)

    report_path = out_dir / "hier_pnr_report.json"
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == report

    # Rule of Iron: dry-run MUST declare pre_route_estimate
    assert report["model_kind"] == "hierarchical_pnr"
    assert report["measurement_kind"] == "pre_route_estimate"
    assert report["pdk"] == pdk
    assert report["leaf_macros_verified"] is False
    assert len(report["leaf_macros"]) == 1

    leaf = report["leaf_macros"][0]
    assert leaf["name"] == preset
    assert leaf["status"] == "dry_run"
    assert leaf["measurement_kind"] == "pre_route_estimate"

    leaf_metrics_path = Path(leaf["artifacts"]["metrics_json"])
    assert leaf_metrics_path.is_file()
    leaf_metrics = json.loads(leaf_metrics_path.read_text(encoding="utf-8"))
    assert leaf_metrics["metrics_version"] == "METRICS2.1"
    assert leaf_metrics["measurement_kind"] == "pre_route_estimate"

    harden_tcl = Path(leaf["artifacts"]["harden_tcl"]).read_text(encoding="utf-8")
    _assert_balanced_braces(harden_tcl)
    for required in (
        "pdngen",
        "repair_timing -setup -hold",
        "extract_parasitics",
        "write_spef",
        "write_abstract_lef",
        "write_timing_model",
        f'set design "{preset}"',
    ):
        assert required in harden_tcl, f"Missing {required!r} in harden_macro.tcl"

    parent = report["parent_assembly"]
    assert parent["status"] == "dry_run"
    assert parent["measurement_kind"] == "pre_route_estimate"
    assert parent["overlap_count"] == 0
    assert parent["macro_count"] == 4  # 2 leaf macros + 2 SRAM macros

    for tcl_key in (
        "place_parent_macros_tcl",
        "verify_parent_readback_tcl",
        "run_parent_assembly_tcl",
    ):
        tcl_text = Path(parent["artifacts"][tcl_key]).read_text(encoding="utf-8")
        _assert_balanced_braces(tcl_text)

    place_tcl = Path(parent["artifacts"]["place_parent_macros_tcl"]).read_text(encoding="utf-8")
    assert "initialize_floorplan" in place_tcl
    assert "cut_rows -halo_width_x" in place_tcl
    assert place_tcl.count("place_macro -macro_name ") == 4

    assembly_tcl = Path(parent["artifacts"]["run_parent_assembly_tcl"]).read_text(encoding="utf-8")
    assert f"{preset}.lef" in assembly_tcl
    assert f"{preset}.lib" in assembly_tcl
    assert "pdngen" in assembly_tcl
    assert "extract_parasitics" in assembly_tcl
    assert "report_checks -path_delay max" in assembly_tcl

    parent_v = Path(parent["artifacts"]["parent_netlist"]).read_text(encoding="utf-8")
    assert f"{preset} u_{preset}_0 (" in parent_v
    assert f"{preset} u_{preset}_1 (" in parent_v
    assert "chain_link_0" in parent_v


def test_lef_lib_and_log_parsers(tmp_path: Path) -> None:
    lef_file = tmp_path / "demo.lef"
    lef_file.write_text(
        """VERSION 5.8 ;
MACRO demo
  CLASS BLOCK ;
  SIZE 50.000 BY 40.000 ;
  PIN clk
    DIRECTION INPUT ;
  END clk
  PIN out_0
    DIRECTION OUTPUT ;
  END out_0
  OBS
    LAYER met1 ;
      RECT 0 0 50 40 ;
  END
END demo
END LIBRARY
""",
        encoding="utf-8",
    )
    lef_info = parse_lef_macro_summary(lef_file, expected_macro="demo")
    assert lef_info["verified"] is True
    assert lef_info["width_um"] == pytest.approx(50.0)
    assert lef_info["height_um"] == pytest.approx(40.0)
    assert lef_info["area_um2"] == pytest.approx(2000.0)
    assert lef_info["pin_count"] == 2
    assert lef_info["has_obs"] is True

    lib_file = tmp_path / "demo.lib"
    lib_file.write_text(
        """library (demo) {
  cell (demo) {
    pin (clk) { direction : input; clock : true; }
    pin (out_0) {
      direction : output;
      timing () { related_pin : "clk"; }
    }
  }
}
""",
        encoding="utf-8",
    )
    lib_info = parse_lib_macro_summary(lib_file, expected_cell="demo")
    assert lib_info["verified"] is True
    assert lib_info["cell_name"] == "demo"
    assert lib_info["timing_arc_count"] == 1

    drc_file = tmp_path / "drc.rpt"
    drc_file.write_text("  violation type: Metal Spacing\n", encoding="utf-8")
    log_info = parse_openroad_log_metrics(
        "Design area 1204 um^2 39% utilization.\n"
        "wns max 0.00\n"
        "tns max 0.00\n"
        "worst slack max 5.630\n"
        "worst slack min 0.721\n",
        drc_rpt_path=drc_file,
    )
    assert log_info["design_area_um2"] == pytest.approx(1204.0)
    assert log_info["utilization_pct"] == pytest.approx(39.0)
    assert log_info["setup_ws_ns"] == pytest.approx(5.63)
    assert log_info["hold_ws_ns"] == pytest.approx(0.721)
    assert log_info["drc_errors"] == 1


def test_invalid_inputs_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        spec_from_preset("nonexistent_block")

    with pytest.raises(ValueError):
        run_hierarchical_pnr(leaf_specs=[], parent_design="top", out_dir=tmp_path)

    with pytest.raises(ValueError):
        run_hierarchical_pnr(
            leaf_specs=[
                LeafBlockSpec(name="a", pdk="asap7", clock_period_ns=1.0),
                LeafBlockSpec(name="b", pdk="sky130", clock_period_ns=10.0),
            ],
            parent_design="mixed_top",
            out_dir=tmp_path,
        )


def test_presets_include_required_tiles() -> None:
    assert "mxdot_gemm_tile" in BLOCK_PRESETS
    assert "gpt_oss_vec_simd" in BLOCK_PRESETS
    assert "e2m1_mul_asic" in BLOCK_PRESETS
    assert "vec_add_fp32" in BLOCK_PRESETS


@pytest.mark.skipif(
    resolve_openroad_command() is None,
    reason="OpenROAD not installed in environment",
)
def test_live_openroad_macro_hardening_and_parent_readback(tmp_path: Path) -> None:
    """Real end-to-end SKY130 leaf hardening + abstract LEF/Lib + parent read-back."""
    out_dir = tmp_path / "live_e2m1_hier"
    spec = spec_from_preset("e2m1_mul_asic", pdk="sky130", clock_period_ns=10.0)
    report = run_hierarchical_pnr(
        leaf_specs=[spec],
        parent_design="e2m1_mul_asic_cluster_top",
        out_dir=out_dir,
        num_instances_per_leaf=2,
        execute=True,
        parent_mode="readback",
    )

    assert report["measurement_kind"] == "post_route_extracted"
    assert report["leaf_macros_verified"] is True

    leaf = report["leaf_macros"][0]
    assert leaf["status"] == "hardened"
    assert leaf["measurement_kind"] == "post_route_extracted"
    assert leaf["lef_verified"] is True
    assert leaf["lib_verified"] is True
    assert leaf["metrics"]["route__drc_errors"] == 0
    assert Path(leaf["artifacts"]["lef"]).stat().st_size > 0
    assert Path(leaf["artifacts"]["lib"]).stat().st_size > 0
    assert Path(leaf["artifacts"]["odb"]).stat().st_size > 0
    assert Path(leaf["artifacts"]["def"]).stat().st_size > 0
    assert Path(leaf["artifacts"]["spef"]).stat().st_size > 0

    parent = report["parent_assembly"]
    assert parent["status"] == "readback_verified"
    assert parent["readback_verified"] is True
    assert parent["cross_macro_paths_checked"] is True
    assert parent["overlap_count"] == 0
    assert parent["setup_ws_ns"] is not None
    assert parent["hold_ws_ns"] is not None
