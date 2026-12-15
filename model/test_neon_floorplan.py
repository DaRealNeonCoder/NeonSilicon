"""Unit and CLI tests for tools/neon_floorplan.py."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools.neon_floorplan import (
    PDKS,
    count_overlaps_and_verify,
    generate_tcl,
    plan_floorplan,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_floorplan.py"

REQUIRED_REPORT_KEYS = {
    "model_kind",
    "design_name",
    "pdk",
    "macro_name",
    "num_macros",
    "die_bbox_um",
    "core_bbox_um",
    "die_area_um2",
    "macro_area_pct",
    "multicast_hpwl_um",
    "overlap_count",
    "macros",
}

VALID_OPENROAD_ORIENTS = {"R0", "R180", "MX", "MY"}


def _assert_multiple(value: float, step: float, tol: float = 1e-6) -> None:
    quotient = value / step
    assert abs(quotient - round(quotient)) < tol, f"{value} is not a multiple of {step}"


def _assert_no_halo_overlaps_and_inside_core(
    report: dict,
    macro_w: float,
    macro_h: float,
    halo: float,
) -> None:
    cx0, cy0, cx1, cy1 = report["core_bbox_um"]
    dx0, dy0, dx1, dy1 = report["die_bbox_um"]
    assert dx0 == 0.0 and dy0 == 0.0
    assert cx0 >= dx0 + report["margin_um"] - 1e-9
    assert cy0 >= dy0 + report["margin_um"] - 1e-9
    assert dx1 >= cx1 + report["margin_um"] - 1e-9
    assert dy1 >= cy1 + report["margin_um"] - 1e-9

    macros = report["macros"]
    assert len(macros) == report["num_macros"]
    seen_insts: set[str] = set()
    for m in macros:
        assert {"inst", "x_um", "y_um", "orient"}.issubset(m.keys())
        assert m["orient"] in VALID_OPENROAD_ORIENTS
        assert m["inst"] not in seen_insts
        seen_insts.add(m["inst"])

        x0 = m["x_um"]
        y0 = m["y_um"]
        x1 = x0 + macro_w
        y1 = y0 + macro_h
        # Strictly inside core_bbox_um with full halo_um clearance.
        assert x0 > cx0 and x1 < cx1
        assert y0 > cy0 and y1 < cy1
        assert x0 - cx0 >= halo - 1e-9
        assert cx1 - x1 >= halo - 1e-9
        assert y0 - cy0 >= halo - 1e-9
        assert cy1 - y1 >= halo - 1e-9

    # Independent O(N^2) check: zero macro-to-macro overlap including halos.
    for i in range(len(macros)):
        ax0 = macros[i]["x_um"] - halo
        ay0 = macros[i]["y_um"] - halo
        ax1 = macros[i]["x_um"] + macro_w + halo
        ay1 = macros[i]["y_um"] + macro_h + halo
        for j in range(i + 1, len(macros)):
            bx0 = macros[j]["x_um"] - halo
            by0 = macros[j]["y_um"] - halo
            bx1 = macros[j]["x_um"] + macro_w + halo
            by1 = macros[j]["y_um"] + macro_h + halo
            overlap_x = min(ax1, bx1) - max(ax0, bx0)
            overlap_y = min(ay1, by1) - max(ay0, by0)
            assert not (overlap_x > 1e-9 and overlap_y > 1e-9), (
                f"Halo overlap between {macros[i]['inst']} and {macros[j]['inst']}"
            )


@pytest.mark.parametrize("pdk", ["asap7", "sky130"])
@pytest.mark.parametrize("num_macros", [4, 8, 16, 32])
def test_ring_floorplan_zero_overlaps_and_grid_snap(
    pdk: str,
    num_macros: int,
) -> None:
    if pdk == "asap7":
        mw, mh, comp_area = 24.0, 20.0, 4000.0
    else:
        mw, mh, comp_area = 180.0, 150.0, 250000.0

    report = plan_floorplan(
        design_name="neongrid_tile",
        pdk=pdk,
        macro_name="u_sram_bank",
        num_macros=num_macros,
        macro_width_um=mw,
        macro_height_um=mh,
        compute_area_um2=comp_area,
    )

    assert REQUIRED_REPORT_KEYS.issubset(report.keys())
    assert report["model_kind"] == "proxy_floorplan"
    assert report["pdk"] == pdk
    assert report["target_util"] == pytest.approx(0.60)
    assert report["overlap_count"] == 0

    spec = PDKS[pdk]
    assert report["halo_um"] == pytest.approx(spec.default_halo_um)
    assert report["margin_um"] == pytest.approx(spec.default_margin_um)

    # Check die/core/macro coordinates snapped to PDK placement grid.
    for x in (
        report["die_bbox_um"][0],
        report["die_bbox_um"][2],
        report["core_bbox_um"][0],
        report["core_bbox_um"][2],
    ):
        _assert_multiple(x, spec.snap_w_um)
    for y in (
        report["die_bbox_um"][1],
        report["die_bbox_um"][3],
        report["core_bbox_um"][1],
        report["core_bbox_um"][3],
    ):
        _assert_multiple(y, spec.snap_h_um)
    for m in report["macros"]:
        _assert_multiple(m["x_um"], spec.snap_w_um)
        _assert_multiple(m["y_um"], spec.snap_h_um)

    _assert_no_halo_overlaps_and_inside_core(report, mw, mh, spec.default_halo_um)

    expected_die_area = report["die_bbox_um"][2] * report["die_bbox_um"][3]
    assert report["die_area_um2"] == pytest.approx(expected_die_area)
    expected_macro_pct = 100.0 * (num_macros * mw * mh) / expected_die_area
    assert report["macro_area_pct"] == pytest.approx(expected_macro_pct, rel=1e-4)
    assert 0.0 < report["macro_area_pct"] < 100.0
    assert report["multicast_hpwl_um"] > 0.0

    # Large macro counts should engage top/bottom rings symmetrically in addition to left/right.
    rings = report["ring_counts"]
    assert rings["left"] == rings["right"]
    assert rings["left"] + rings["right"] + rings["top"] + rings["bottom"] == num_macros
    if num_macros >= 16:
        assert rings["top"] > 0 and rings["bottom"] > 0


@pytest.mark.parametrize("num_macros", [1, 2, 3, 5])
def test_small_and_odd_macro_counts(num_macros: int) -> None:
    report = plan_floorplan(
        design_name="kv_ctrl",
        pdk="asap7",
        macro_name="kv_sram",
        num_macros=num_macros,
        macro_width_um=16.0,
        macro_height_um=12.0,
        compute_area_um2=1200.0,
        halo_um=0.0 if num_macros == 1 else None,
    )
    assert report["overlap_count"] == 0
    _assert_no_halo_overlaps_and_inside_core(
        report, 16.0, 12.0, report["halo_um"]
    )


@pytest.mark.parametrize("pdk", ["asap7", "sky130"])
def test_monotonic_area_and_hpwl_with_macro_count(pdk: str) -> None:
    mw, mh = (20.0, 18.0) if pdk == "asap7" else (160.0, 140.0)
    comp = 2500.0 if pdk == "asap7" else 160000.0
    reports = [
        plan_floorplan(
            design_name="scale_test",
            pdk=pdk,
            macro_name="bank",
            num_macros=n,
            macro_width_um=mw,
            macro_height_um=mh,
            compute_area_um2=comp,
        )
        for n in (4, 8, 16, 32)
    ]
    for prev, curr in zip(reports, reports[1:]):
        assert curr["die_area_um2"] > prev["die_area_um2"]
        assert curr["multicast_hpwl_um"] > prev["multicast_hpwl_um"]


def test_openroad_tcl_syntax_and_consistency(tmp_path: Path) -> None:
    tcl_file = tmp_path / "floorplan" / "neongrid.tcl"
    report = plan_floorplan(
        design_name="neongrid_soc",
        pdk="asap7",
        macro_name="w_sram",
        num_macros=16,
        macro_width_um=22.0,
        macro_height_um=16.0,
        compute_area_um2=3600.0,
        tcl_path=tcl_file,
    )

    tcl = tcl_file.read_text(encoding="utf-8")
    assert tcl == generate_tcl(report)
    assert tcl.count("{") == tcl.count("}")

    init_match = re.search(
        r"^initialize_floorplan\s+-die_area\s+\{([^}]+)\}\s+-core_area\s+\{([^}]+)\}\s+-site\s+(\S+)\s*$",
        tcl,
        re.MULTILINE,
    )
    assert init_match is not None
    die_nums = [float(v) for v in init_match.group(1).split()]
    core_nums = [float(v) for v in init_match.group(2).split()]
    assert die_nums == pytest.approx(report["die_bbox_um"])
    assert core_nums == pytest.approx(report["core_bbox_um"])
    assert init_match.group(3) == "asap7sc7p5t"

    ext_match = re.search(r"^set_macro_extension\s+(\d+)\s*$", tcl, re.MULTILINE)
    assert ext_match is not None
    assert int(ext_match.group(1)) >= 1

    place_matches = re.findall(
        r"^place_macro\s+-macro_name\s+(\S+)\s+-location\s+\{([^}]+)\}\s+-orientation\s+(\S+)\s*$",
        tcl,
        re.MULTILINE,
    )
    assert len(place_matches) == 16
    for (inst, loc_str, orient), m in zip(place_matches, report["macros"]):
        lx, ly = (float(v) for v in loc_str.split())
        assert inst == m["inst"]
        assert lx == pytest.approx(m["x_um"])
        assert ly == pytest.approx(m["y_um"])
        assert orient == m["orient"]


def test_overlap_verifier_detects_bad_placements() -> None:
    overlapping = [
        {"inst": "m0", "x_um": 10.0, "y_um": 10.0, "orient": "R0"},
        {"inst": "m1", "x_um": 20.0, "y_um": 10.0, "orient": "MY"},
    ]
    assert count_overlaps_and_verify(
        overlapping,
        macro_width_um=12.0,
        macro_height_um=12.0,
        core_bbox_um=[0.0, 0.0, 100.0, 100.0],
        halo_um=2.0,
    ) == 1

    with pytest.raises(RuntimeError):
        count_overlaps_and_verify(
            [{"inst": "m0", "x_um": 1.0, "y_um": 10.0, "orient": "R0"}],
            macro_width_um=10.0,
            macro_height_um=10.0,
            core_bbox_um=[0.0, 0.0, 50.0, 50.0],
            halo_um=2.0,
        )


def test_invalid_inputs_rejected() -> None:
    base = dict(
        design_name="top",
        pdk="asap7",
        macro_name="sram",
        num_macros=4,
        macro_width_um=10.0,
        macro_height_um=10.0,
        compute_area_um2=500.0,
    )
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "design_name": "1bad"})
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "macro_name": ""})
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "pdk": "gf180"})
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "num_macros": 0})
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "macro_width_um": -5.0})
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "compute_area_um2": 0.0})
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "target_util": 1.2})
    with pytest.raises(ValueError):
        plan_floorplan(**{**base, "halo_um": -1.0})


def test_cli_execution_with_tcl_and_json(tmp_path: Path) -> None:
    tcl_path = tmp_path / "out" / "fp.tcl"
    json_path = tmp_path / "out" / "fp.json"
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--design-name",
        "gpt_oss_tile",
        "--pdk",
        "sky130",
        "--macro-name",
        "kv_bank",
        "--num-macros",
        "8",
        "--macro-width-um",
        "180.0",
        "--macro-height-um",
        "140.0",
        "--compute-area-um2",
        "200000.0",
        "--target-util",
        "0.55",
        "--tcl",
        str(tcl_path),
        "--json",
        str(json_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stdout_data = json.loads(proc.stdout)
    file_data = json.loads(json_path.read_text(encoding="utf-8"))

    assert stdout_data == file_data
    assert stdout_data["model_kind"] == "proxy_floorplan"
    assert stdout_data["pdk"] == "sky130"
    assert stdout_data["overlap_count"] == 0
    assert len(stdout_data["macros"]) == 8
    assert tcl_path.is_file()
    tcl_text = tcl_path.read_text(encoding="utf-8")
    assert "initialize_floorplan -die_area" in tcl_text
    assert "-site unithd" in tcl_text
    assert "set_macro_extension" in tcl_text
    assert tcl_text.count("place_macro -macro_name") == 8
