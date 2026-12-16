"""Tests for tools/neon_route_eval.py (FastRoute vs CUGR 2.0 global-router benchmark)."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from tools.neon_eco import RunAssets
from tools.neon_route_eval import (
    RouterEvalResult,
    build_comparison,
    generate_fastroute_tcl,
    parse_cugr2_log,
    parse_fastroute_log,
    run_cugr2_eval,
    run_route_eval,
)


SAMPLE_FASTROUTE_LOG = """
[INFO GRT-0020] Min routing layer: Metal2
[INFO GRT-0021] Max routing layer: Metal5
[INFO GRT-0111] Final number of vias: 1038
[INFO GRT-0112] Final usage 3D: 3603

[INFO GRT-0096] Final congestion report:
Layer         Resource        Demand        Usage (%)    Max H / Max V / Total Overflow
---------------------------------------------------------------------------------------
Metal2            1605           283           17.63%             0 /  0 /  0
Metal3            1605           206           12.83%             0 /  0 /  0
---------------------------------------------------------------------------------------
Total             5792           489            8.44%             0 /  0 /  0

[INFO GRT-0018] Total wirelength: 7022 um
[INFO GRT-0014] Routed nets: 172
[INFO GRT-0303] Global routing runtime = 00:00:00
NEON_GRT_STA_START
worst slack max -1.2046
worst slack min 1.3133
tns max -4.2990
NEON_GRT_STA_END
NEON_ROUTE_EVAL_DONE
"""


def _sample_assets(tmp_path: Path) -> RunAssets:
    odb = tmp_path / "blk.odb"
    sdc = tmp_path / "blk.sdc"
    lib = tmp_path / "blk.lib"
    for f in (odb, sdc, lib):
        f.write_text("# stub\n", encoding="utf-8")
    return RunAssets(
        design_name="blk",
        pdk="gf180mcuD",
        std_cell_library="gf180mcu_fd_sc_mcu7t5v0",
        odb_path=str(odb),
        sdc_path=str(sdc),
        liberty_paths=[str(lib)],
        corner="*_ss_125C_4v50",
        rt_min_layer="Metal2",
        rt_max_layer="Metal5",
    )


def test_generate_fastroute_tcl_contains_clear_and_grt(tmp_path: Path) -> None:
    assets = _sample_assets(tmp_path)
    tcl = generate_fastroute_tcl(assets, tmp_path / "out.guide", congestion_iterations=25)
    assert "odb::dbWire_destroy" in tcl
    assert "clearGuides" in tcl
    assert "set_routing_layers -signal Metal2-Metal5 -clock Metal2-Metal5" in tcl
    assert "global_route -congestion_iterations 25 -allow_congestion -verbose" in tcl
    assert "estimate_parasitics -global_routing" in tcl
    assert "write_guides" in tcl


def test_parse_fastroute_and_cugr2_logs() -> None:
    parsed = parse_fastroute_log(SAMPLE_FASTROUTE_LOG)
    assert parsed["wirelength_um"] == pytest.approx(7022.0)
    assert parsed["via_count"] == 1038
    assert parsed["routed_nets"] == 172
    assert parsed["resource_usage_pct"] == pytest.approx(8.44)
    assert parsed["overflow_total"] == 0
    assert parsed["overflow_max_h"] == 0
    assert parsed["overflow_max_v"] == 0
    assert parsed["post_grt_setup_wns_ns"] == pytest.approx(-1.2046)
    assert parsed["post_grt_hold_wns_ns"] == pytest.approx(1.3133)
    assert parsed["post_grt_setup_tns_ns"] == pytest.approx(-4.2990)

    cu_log = "Total wirelength: 6810.5\nTotal via count: 980\nTotal overflow: 0\n"
    cu_parsed = parse_cugr2_log(cu_log)
    assert cu_parsed["wirelength_um"] == pytest.approx(6810.5)
    assert cu_parsed["via_count"] == 980
    assert cu_parsed["overflow_total"] == 0


def test_cugr2_unavailable_reports_honestly(tmp_path: Path) -> None:
    assets = _sample_assets(tmp_path)
    res = run_cugr2_eval(assets, tmp_path / "out", cugr2_bin=str(tmp_path / "does_not_exist"))
    assert res.router == "cugr2"
    assert res.status == "unavailable"
    assert res.measurement_kind == "pre_route_estimate"
    assert res.reason is not None and "cugr2" in res.reason


def test_build_comparison_both_modes() -> None:
    fr = RouterEvalResult(
        router="fastroute",
        status="ok",
        wirelength_um=10000.0,
        via_count=1000,
        overflow_total=2,
        post_grt_setup_wns_ns=-0.5,
        runtime_s=10.0,
    )
    cu_unavail = RouterEvalResult(router="cugr2", status="unavailable", reason="missing")
    cmp_unavail = build_comparison(fr, cu_unavail)
    assert cmp_unavail["status"] == "cugr2_unavailable"
    assert cmp_unavail["fastroute_baseline"]["wirelength_um"] == 10000.0

    cu_ok = RouterEvalResult(
        router="cugr2",
        status="ok",
        wirelength_um=9500.0,
        via_count=900,
        overflow_total=0,
        runtime_s=5.0,
    )
    cmp_ok = build_comparison(fr, cu_ok)
    assert cmp_ok["status"] == "compared"
    assert cmp_ok["wirelength_delta_pct"] == pytest.approx(-5.0)
    assert cmp_ok["via_count_delta_pct"] == pytest.approx(-10.0)
    assert cmp_ok["overflow_delta"] == -2
    assert cmp_ok["runtime_ratio_cugr2_over_fastroute"] == pytest.approx(0.5)


def test_run_route_eval_end_to_end_mocked(tmp_path: Path) -> None:
    assets = _sample_assets(tmp_path)
    fake_or = tmp_path / "fake_or.sh"
    fake_or.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "tcl=\"$3\"\n"
        "outdir=\"$(dirname \"$tcl\")\"\n"
        "touch \"$outdir/blk.fastroute.guide\"\n"
        f"cat <<'EOF'\n{SAMPLE_FASTROUTE_LOG}\nEOF\n",
        encoding="utf-8",
    )
    fake_or.chmod(fake_or.stat().st_mode | stat.S_IEXEC)

    # With CUGR2 absent
    rep = run_route_eval(
        assets,
        tmp_path / "eval_no_cugr",
        cugr2_bin=str(tmp_path / "missing_cugr2"),
        openroad_cmd=[str(fake_or)],
    )
    assert rep.measurement_kind == "pre_route_estimate"
    assert rep.fastroute.status == "ok"
    assert rep.fastroute.wirelength_um == pytest.approx(7022.0)
    assert rep.fastroute.via_count == 1038
    assert rep.cugr2.status == "unavailable"
    assert rep.comparison["status"] == "cugr2_unavailable"
    assert (tmp_path / "eval_no_cugr" / "blk.route_eval.json").exists()

    # With fake CUGR2 present
    fake_cugr = tmp_path / "fake_cugr2.sh"
    fake_cugr.write_text(
        "#!/usr/bin/env bash\n"
        "echo 'Total wirelength: 6800.0'\n"
        "echo 'Total via count: 990'\n"
        "echo 'Total overflow: 0'\n",
        encoding="utf-8",
    )
    fake_cugr.chmod(fake_cugr.stat().st_mode | stat.S_IEXEC)
    lef = tmp_path / "blk.lef"
    deff = tmp_path / "blk.def"
    lef.write_text("# lef\n", encoding="utf-8")
    deff.write_text("# def\n", encoding="utf-8")

    rep2 = run_route_eval(
        assets,
        tmp_path / "eval_with_cugr",
        cugr2_bin=str(fake_cugr),
        lef_path=str(lef),
        def_path=str(deff),
        openroad_cmd=[str(fake_or)],
    )
    assert rep2.cugr2.status == "ok"
    assert rep2.cugr2.wirelength_um == pytest.approx(6800.0)
    assert rep2.comparison["status"] == "compared"
    assert rep2.comparison["wirelength_delta_pct"] < 0
