"""Tests for tools/neon_bench_suite.py (Phase B5 fixed commercial-benchmark suite)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

from tools import neon_bench_suite as nbs


REPO_ROOT = Path(__file__).resolve().parent.parent


def _entry_map(snapshot: dict) -> dict[tuple[str, str], dict]:
    return {(e["design"], e["pdk"]): e for e in snapshot["entries"]}


def _make_measured_pair(
    snapshot: dict,
    design: str = "vec_add_fp32",
    pdk: str = "sky130A",
    **ppa_overrides,
) -> dict:
    snap = copy.deepcopy(snapshot)
    for e in snap["entries"]:
        if e["design"] == design and e["pdk"] == pdk:
            e["status"] = "measured"
            e["measurement_kind"] = "post_route_extracted"
            e["run_tag"] = e["run_tag"] or "synthetic_run"
            e["metrics_path"] = e["metrics_path"] or f"asic/{design}/runs/synthetic/final/metrics.json"
            base_ppa = {
                "fmax_mhz": 50.0,
                "setup_ws_ns": 1.0,
                "setup_wns_ns": 0.0,
                "setup_tns_ns": 0.0,
                "hold_ws_ns": 0.15,
                "hold_wns_ns": 0.0,
                "core_area_um2": 40000.0,
                "die_area_um2": 50000.0,
                "stdcell_area_um2": 25000.0,
                "instance_count": 3000,
                "utilization_pct": 62.5,
                "wirelength_um": 80000.0,
                "power_total_w": 0.0025,
                "drc_errors": 0,
                "lvs_errors": 0,
                "antenna_violations": 0,
                "max_slew_violations": 10,
                "max_cap_violations": 0,
                "max_fanout_violations": 20,
            }
            base_ppa.update(ppa_overrides)
            e["ppa"] = base_ppa
    return snap


# ---------------------------------------------------------------------------
# 1. Manifest integrity & RTL verification
# ---------------------------------------------------------------------------


def test_locked_manifest_structure() -> None:
    names = [d.name for d in nbs.BENCHMARK_DESIGNS]
    assert names == [
        "mxdot_fma",
        "vec_add_fp32",
        "sdram_ctrl",
        "weight_dma_burst",
        "gpt_oss_top",
        "mxdot_gemm_tile",
    ]
    assert nbs.PDKS == ("sky130A", "gf180mcuD", "ihp-sg13g2", "asap7")
    by_cat = {cat: [d.name for d in nbs.BENCHMARK_DESIGNS if d.category == cat] for cat in nbs.CATEGORIES}
    assert by_cat == {
        "arithmetic": ["mxdot_fma", "vec_add_fp32"],
        "control_mem": ["sdram_ctrl", "weight_dma_burst"],
        "soc_tile": ["gpt_oss_top", "mxdot_gemm_tile"],
    }


def test_verify_manifest_real_repo() -> None:
    res = nbs.verify_manifest(REPO_ROOT)
    assert res["valid"] is True
    assert res["designs"] == 6
    assert res["pdks"] == 4
    assert res["matrix_pairs"] == 24
    assert res["rtl_files_checked"] == 14
    assert res["missing_rtl_files"] == []


def test_verify_manifest_detects_missing_rtl(tmp_path: Path) -> None:
    res = nbs.verify_manifest(tmp_path)
    assert res["valid"] is False
    assert len(res["missing_rtl_files"]) == 14
    assert any("mxdot_fma.sv" in err for err in res["errors"])


# ---------------------------------------------------------------------------
# 2. Real repository collection & baseline snapshot
# ---------------------------------------------------------------------------


def test_collect_real_repo_honest_harvest() -> None:
    snap = nbs.collect_suite(REPO_ROOT)
    assert nbs.validate_snapshot(snap) == []
    assert snap["summary"]["total_pairs"] == 24
    if snap["summary"]["measured_pairs"] == 0:
        pytest.skip("local gitignored asic/*/runs and build/ artifacts not present")
    assert snap["summary"]["measured_pairs"] >= 2

    emap = _entry_map(snap)

    # Real SKY130 runs must be harvested as post_route_extracted.
    for design in ("vec_add_fp32", "sdram_ctrl"):
        e = emap[(design, "sky130A")]
        assert e["status"] == "measured"
        assert e["measurement_kind"] == "post_route_extracted"
        assert e["ppa"]["die_area_um2"] > 0
        assert e["ppa"]["instance_count"] > 0
        assert e["ppa"]["fmax_mhz"] > 0
        assert e["ppa"]["drc_errors"] >= 0
        assert e["ppa"]["lvs_errors"] >= 0

    # Strict identity honesty: asic/weight_dma (weight_dma) must NOT be mapped to weight_dma_burst,
    # and asic/neon_mxdot (tt_um_neon_mxdot) must NOT be mapped to standalone mxdot_fma.
    for design in ("weight_dma_burst", "mxdot_fma"):
        e = emap[(design, "sky130A")]
        if e["status"] == "measured":
            run = (REPO_ROOT / e["metrics_path"]).parent.parent
            assert run.parent.parent.name == design
            assert json.loads((run / "resolved.json").read_text())["DESIGN_NAME"] == design
        else:
            assert e["measurement_kind"] == "missing"
            assert all(v is None for v in e["ppa"].values())


def test_committed_baseline_snapshot_valid() -> None:
    baseline_path = REPO_ROOT / "docs" / "benchmark-suite.json"
    assert baseline_path.is_file()
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert nbs.validate_snapshot(data) == []
    assert data["summary"]["total_pairs"] == 24
    assert data["summary"]["measured_pairs"] + data["summary"]["unhardened_pairs"] == 24


# ---------------------------------------------------------------------------
# 3. Unhardened honesty invariants
# ---------------------------------------------------------------------------


def test_validate_snapshot_rejects_fabricated_unhardened_ppa() -> None:
    snap = nbs.collect_suite(REPO_ROOT)
    for e in snap["entries"]:
        if e["status"] == "unhardened":
            e["ppa"]["fmax_mhz"] = 250.0
            break
    errs = nbs.validate_snapshot(snap)
    assert any("fabrication forbidden" in err for err in errs)


def test_validate_snapshot_rejects_unhardened_with_extracted_kind() -> None:
    snap = nbs.collect_suite(REPO_ROOT)
    for e in snap["entries"]:
        if e["status"] == "unhardened":
            e["measurement_kind"] = "post_route_extracted"
            break
    errs = nbs.validate_snapshot(snap)
    assert any("measurement_kind='missing'" in err for err in errs)


# ---------------------------------------------------------------------------
# 4. Extra run roots, ASAP7 ingestion, & strict DESIGN_NAME guard
# ---------------------------------------------------------------------------


def test_collect_ingests_asap7_metrics_and_rejects_wrong_design_name(tmp_path: Path) -> None:
    # 1. Synthetic ASAP7 metrics.json (matching tools/asap7_metrics.py schema).
    asap7_dir = tmp_path / "mxdot_fma"
    asap7_dir.mkdir(parents=True)
    asap7_payload = {
        "measurement_kind": "post_route_extracted",
        "extracted_TT__timing__setup__ws": 420.0,  # 0.42 ns
        "extracted_TT__timing__setup__tns": 0.0,
        "extracted_TT__timing__hold__ws": 35.0,  # 0.035 ns
        "extracted_TT__timing__reg_to_reg__fmax__clock:core_clk": 505_000_000.0,  # 505 MHz
        "extracted_SS__timing__setup__ws": 120.0,  # 0.12 ns (worst setup corner)
        "extracted_SS__timing__setup__tns": 0.0,
        "extracted_FF__timing__hold__ws": 15.0,  # 0.015 ns (worst hold corner)
        "extracted_TT__design__die__area": 2400.5,
        "extracted_TT__design__core__area": 2000.0,
        "extracted_TT__design__instance__area": 1400.0,
        "extracted_TT__design__instance__count__stdcell": 950,
        "extracted_TT__design__instance__utilization": 0.70,
        "extracted_TT__design__max_slew_violation__count": 0,
        "extracted_TT__design__max_cap_violation__count": 0,
        "extracted_TT__design__max_fanout_violation__count": 0,
        "detailed_route__route__drc_errors": 0,
        "detailed_route__route__wirelength": 12345.0,
    }
    (asap7_dir / "metrics.json").write_text(json.dumps(asap7_payload), encoding="utf-8")

    # 2. Synthetic LibreLane run with mismatched DESIGN_NAME (must be rejected!).
    bad_run = tmp_path / "weight_dma_burst" / "runs" / "bad_run"
    (bad_run / "final").mkdir(parents=True)
    (bad_run / "resolved.json").write_text(
        json.dumps({"DESIGN_NAME": "weight_dma", "PDK": "sky130A", "CLOCK_PERIOD": 20.0}),
        encoding="utf-8",
    )
    (bad_run / "final" / "metrics.json").write_text(
        json.dumps({"timing__setup__ws": 5.0, "design__die__area": 10000.0, "route__drc_errors": 0}),
        encoding="utf-8",
    )

    snap = nbs.collect_suite(tmp_path, run_roots=[tmp_path])
    assert nbs.validate_snapshot(snap) == []
    emap = _entry_map(snap)

    asap7_e = emap[("mxdot_fma", "asap7")]
    assert asap7_e["status"] == "measured"
    assert asap7_e["measurement_kind"] == "post_route_extracted"
    assert asap7_e["ppa"]["fmax_mhz"] == pytest.approx(505.0)
    assert asap7_e["ppa"]["setup_ws_ns"] == pytest.approx(0.12)
    assert asap7_e["ppa"]["hold_ws_ns"] == pytest.approx(0.015)
    assert asap7_e["ppa"]["die_area_um2"] == pytest.approx(2400.5)
    assert asap7_e["ppa"]["instance_count"] == 950
    assert asap7_e["ppa"]["drc_errors"] == 0

    # Mismatched DESIGN_NAME was strictly rejected.
    assert emap[("weight_dma_burst", "sky130A")]["status"] == "unhardened"


# ---------------------------------------------------------------------------
# 5. Regression detection (timing, area, power, DRC/LVS/antenna/DRV)
# ---------------------------------------------------------------------------


def test_lint_only_run_has_no_physical_measurement(tmp_path: Path) -> None:
    spec = nbs.DESIGN_BY_NAME["mxdot_gemm_tile"]
    metrics = tmp_path / "final" / "metrics.json"
    metrics.parent.mkdir()
    metrics.write_text(json.dumps({"design__lint_error__count": 0}))
    resolved = {"DESIGN_NAME": spec.name, "CLOCK_PERIOD": 20, "PDK": "sky130A"}
    assert nbs._parse_librelane_entry(spec, "sky130A", metrics, tmp_path, resolved) is None


def test_asap7_fmax_prefers_all_paths_in_either_order(tmp_path: Path) -> None:
    spec = nbs.DESIGN_BY_NAME["gpt_oss_top"]
    metrics = tmp_path / "metrics.json"
    data = {
        "measurement_kind": "post_route_extracted",
        "extracted_TT__timing__reg_to_reg__fmax__clock:core_clk": 332950000,
        "extracted_TT__timing__fmax": 317130000,
        "extracted_FF__timing__fmax": 467760000,
    }
    for payload in (data, dict(reversed(list(data.items())))):
        metrics.write_text(json.dumps(payload))
        entry = nbs._parse_asap7_entry(spec, metrics, tmp_path)
        assert entry["ppa"]["fmax_mhz"] == pytest.approx(317.13)


def test_compare_identical_passes() -> None:
    snap = nbs.collect_suite(REPO_ROOT)
    report = nbs.compare_snapshots(snap, snap)
    assert report["passed"] is True
    assert report["regressions"] == 0
    assert report["compared_measured"] == snap["summary"]["measured_pairs"]


def test_compare_detects_timing_area_power_drc_drv_regressions() -> None:
    empty_snap = nbs.collect_suite(REPO_ROOT)
    base = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A")

    # Setup WNS regression.
    cur_wns = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A", setup_wns_ns=-0.25)
    r_wns = nbs.compare_snapshots(base, cur_wns, max_wns_regression_ns=0.05)
    assert r_wns["passed"] is False
    assert r_wns["regressions"] == 1
    assert any("setup WNS regressed" in msg for row in r_wns["results"] for msg in row["reasons"])

    # Hold WNS regression.
    cur_hold = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A", hold_wns_ns=-0.10)
    r_hold = nbs.compare_snapshots(base, cur_hold, max_wns_regression_ns=0.0)
    assert r_hold["passed"] is False
    assert any("hold WNS regressed" in msg for row in r_hold["results"] for msg in row["reasons"])

    # Area increase > 5% fails; <= 5% passes.
    cur_area_bad = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A", die_area_um2=53000.0)  # +6%
    cur_area_ok = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A", die_area_um2=52000.0)  # +4%
    assert nbs.compare_snapshots(base, cur_area_bad, max_area_increase_pct=5.0)["passed"] is False
    assert nbs.compare_snapshots(base, cur_area_ok, max_area_increase_pct=5.0)["passed"] is True

    # Power increase > 5% fails.
    cur_pwr = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A", power_total_w=0.0028)  # +12%
    r_pwr = nbs.compare_snapshots(base, cur_pwr, max_power_increase_pct=5.0)
    assert r_pwr["passed"] is False
    assert any("power_total_w increased" in msg for row in r_pwr["results"] for msg in row["reasons"])

    # New DRC error fails.
    cur_drc = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A", drc_errors=2)
    r_drc = nbs.compare_snapshots(base, cur_drc, max_drc_increase=0)
    assert r_drc["passed"] is False
    assert any("DRC errors increased" in msg for row in r_drc["results"] for msg in row["reasons"])

    # New DRV (slew / cap / fanout) violation fails.
    cur_drv = _make_measured_pair(empty_snap, "vec_add_fp32", "sky130A", max_slew_violations=15)
    r_drv = nbs.compare_snapshots(base, cur_drv, max_drv_increase=0)
    assert r_drv["passed"] is False
    assert any("max-slew violations increased" in msg for row in r_drv["results"] for msg in row["reasons"])


def test_compare_newly_measured_vs_lost_measurement() -> None:
    base = nbs.collect_suite(REPO_ROOT)
    # Newly measured pair is NOT a regression.
    cur_gain = _make_measured_pair(base, "mxdot_gemm_tile", "asap7")
    r_gain = nbs.compare_snapshots(base, cur_gain)
    assert r_gain["passed"] is True
    assert r_gain["newly_measured"] == 1

    # Losing a previously measured pair IS a regression unless explicitly allowed.
    r_loss = nbs.compare_snapshots(cur_gain, base)
    assert r_loss["passed"] is False
    assert r_loss["regressions"] == 1
    r_loss_ok = nbs.compare_snapshots(cur_gain, base, allow_unhardened_regression=True)
    assert r_loss_ok["passed"] is True


# ---------------------------------------------------------------------------
# 6. CLI exit codes & rendering
# ---------------------------------------------------------------------------


def test_cli_verify_collect_compare_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline_path = REPO_ROOT / "docs" / "benchmark-suite.json"
    out_snap = tmp_path / "current.json"
    out_cmp = tmp_path / "cmp.json"

    assert nbs.main(["verify", "--repo-root", str(REPO_ROOT), "--snapshot", str(baseline_path)]) == 0
    assert nbs.main(["collect", "--repo-root", str(REPO_ROOT), "--output", str(out_snap), "--summary"]) == 0
    assert out_snap.is_file()

    # Comparing identical measurements passes even when the current run has violations.
    assert nbs.main(["compare", str(out_snap), str(out_snap), "--format", "markdown", "--output", str(out_cmp)]) == 0
    assert json.loads(out_cmp.read_text(encoding="utf-8"))["passed"] is True

    # Regression exit code 1 (fall back to committed baseline if local collect has 0 measured runs).
    out_data = json.loads(out_snap.read_text(encoding="utf-8"))
    cmp_base = out_snap if any(e["status"] == "measured" for e in out_data["entries"]) else baseline_path
    reg_snap = json.loads(cmp_base.read_text(encoding="utf-8"))
    for e in reg_snap["entries"]:
        if e["status"] == "measured":
            e["ppa"]["drc_errors"] = (e["ppa"]["drc_errors"] or 0) + 5
            break
    reg_path = tmp_path / "regressed.json"
    reg_path.write_text(json.dumps(reg_snap), encoding="utf-8")
    assert nbs.main(["compare", str(cmp_base), str(reg_path), "--format", "text"]) == 1

    # Invalid JSON exit code 2.
    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    assert nbs.main(["compare", str(baseline_path), str(bad_path)]) == 2
    capsys.readouterr()


def test_archived_evidence_matches_snapshot_and_rejects_stale_power():
    snapshot = json.loads((REPO_ROOT / "docs/benchmark-suite.json").read_text())
    archive = REPO_ROOT / "docs/evidence/b5"
    assert nbs.verify_evidence(snapshot, archive) == []
    entry = next(e for e in snapshot["entries"] if e["ppa"]["power_total_w"] is not None)
    entry["ppa"]["power_total_w"] += 0.01
    assert any("ppa differs" in error for error in nbs.verify_evidence(snapshot, archive))
