"""Tests for tools/neon_eco.py (incremental OpenROAD/OpenDB .odb ECO engine)."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from tools.neon_eco import (
    EcoConfig,
    EcoMetrics,
    RunAssets,
    VALID_MODES,
    compute_eco_delta,
    discover_run_assets,
    generate_eco_tcl,
    parse_drc_violations,
    parse_eco_phase_metrics,
    parse_local_remap_candidates,
    run_eco,
)


SAMPLE_OPENROAD_LOG = """
NEON_ECO_PHASE_START BEFORE
NEON_WNS_MAX
worst slack max -1.4201
NEON_WNS_MIN
worst slack min 1.2976
NEON_TNS_MAX
tns max -5.5525
NEON_TNS_MIN
tns min 0.0000
NEON_CHECK_TYPES
max slew

Pin                                    Limit    Slew   Slack
------------------------------------------------------------
_113_/ZN                                3.00    3.62   -0.62 (VIOLATED)
_115_/A1                                3.00    3.62   -0.62 (VIOLATED)

max capacitance

Pin                                    Limit     Cap   Slack
------------------------------------------------------------
_120_/ZN                                0.50    0.65   -0.15 (VIOLATED)

NEON_POWER
Group                    Internal    Switching      Leakage        Total
------------------------------------------------------------------------
Total                3.011358e-03 1.168226e-03 2.983311e-07 4.179883e-03 100.0%
NEON_DESIGN_AREA
Design area 5310 um^2 64% utilization.
NEON_INSTANCE_COUNTS 505 205
NEON_ECO_PHASE_END BEFORE
NEON_REMAP_CANDIDATE _099_|sky130_fd_sc_hd__oai21_1|-1.1306|110.88|2|5.2465|replace_cell|sky130_fd_sc_hd__oai21_2|1
NEON_REMAP_CANDIDATE _187_|sky130_fd_sc_hd__oai21_4|-1.1994|96.32|1|4.9732|pin_swap_and_resize||0
NEON_LEAKAGE_SWAPS 7
NEON_ECO_PHASE_START AFTER
NEON_WNS_MAX
worst slack max -0.8500
NEON_WNS_MIN
worst slack min 1.3100
NEON_TNS_MAX
tns max -2.1000
NEON_TNS_MIN
tns min 0.0000
NEON_CHECK_TYPES
NEON_POWER
Group                    Internal    Switching      Leakage        Total
------------------------------------------------------------------------
Total                2.950000e-03 1.150000e-03 2.100000e-07 4.100210e-03 100.0%
NEON_DESIGN_AREA
Design area 5360 um^2 65% utilization.
NEON_INSTANCE_COUNTS 260 208
NEON_ECO_PHASE_END AFTER
NEON_ECO_DONE
"""


def _make_fake_run_dir(tmp_path: Path) -> Path:
    rdir = tmp_path / "run_demo"
    (rdir / "final" / "odb").mkdir(parents=True)
    (rdir / "final" / "sdc").mkdir(parents=True)
    (rdir / "final" / "spef" / "nom").mkdir(parents=True)

    odb = rdir / "final" / "odb" / "demo_top.odb"
    sdc = rdir / "final" / "sdc" / "demo_top.sdc"
    spef = rdir / "final" / "spef" / "nom" / "demo_top.nom.spef"
    lib_ss = tmp_path / "demo_ss.lib"
    lib_tt = tmp_path / "demo_tt.lib"
    rcx = tmp_path / "rcx.rules"
    for f in (odb, sdc, spef, lib_ss, lib_tt, rcx):
        f.write_text("# stub\n", encoding="utf-8")

    resolved = {
        "DESIGN_NAME": "demo_top",
        "PDK": "sky130A",
        "STD_CELL_LIBRARY": "sky130_fd_sc_hd",
        "RT_MIN_LAYER": "met1",
        "RT_MAX_LAYER": "met5",
        "GRT_LAYER_ADJUSTMENTS": [0.99, 0, 0, 0, 0, 0],
        "LIB": {
            "*_tt_025C_1v80": [str(lib_tt)],
            "*_ss_100C_1v60": [str(lib_ss)],
        },
        "RCX_RULESETS": {"nom_*": str(rcx)},
    }
    (rdir / "resolved.json").write_text(json.dumps(resolved), encoding="utf-8")
    (rdir / "final" / "metrics.json").write_text(
        json.dumps({"flow__runtime__total": 120.0}), encoding="utf-8"
    )
    return rdir


def test_discover_run_assets_selects_corner_and_rules(tmp_path: Path) -> None:
    rdir = _make_fake_run_dir(tmp_path)
    assets_ss = discover_run_assets(rdir, corner="ss")
    assert assets_ss.design_name == "demo_top"
    assert assets_ss.pdk == "sky130A"
    assert assets_ss.corner == "*_ss_100C_1v60"
    assert assets_ss.liberty_paths[0].endswith("demo_ss.lib")
    assert assets_ss.rcx_rules_path is not None and assets_ss.rcx_rules_path.endswith("rcx.rules")
    assert assets_ss.spef_path is not None and assets_ss.spef_path.endswith("demo_top.nom.spef")
    assert assets_ss.rt_min_layer == "met1"
    assert assets_ss.rt_max_layer == "met5"
    assert assets_ss.full_pnr_wall_s == 120.0

    assets_tt = discover_run_assets(rdir, corner="tt")
    assert assets_tt.corner == "*_tt_025C_1v80"
    assert assets_tt.liberty_paths[0].endswith("demo_tt.lib")


def test_discover_run_assets_missing_resolved_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_run_assets(tmp_path / "nonexistent")


@pytest.mark.parametrize("mode", VALID_MODES)
def test_generate_eco_tcl_all_modes(tmp_path: Path, mode: str) -> None:
    rdir = _make_fake_run_dir(tmp_path)
    assets = discover_run_assets(rdir, corner="ss")
    out_dir = tmp_path / f"out_{mode}"
    tcl, artifacts = generate_eco_tcl(assets, out_dir, EcoConfig(mode=mode))

    assert "read_db" in tcl
    assert "read_liberty" in tcl
    assert "read_sdc" in tcl
    assert "NEON_ECO_PHASE_START BEFORE" in tcl
    assert "NEON_ECO_PHASE_START AFTER" in tcl
    assert "remove_fillers" in tcl
    assert "detailed_placement" in tcl
    assert tcl.index("set eco_before(") < tcl.index("detailed_placement")
    assert tcl.index("detailed_placement") < tcl.index("odb::dbWire_destroy")
    assert tcl.index("odb::dbWire_destroy") < tcl.index("global_route -congestion_iterations")
    assert "if {[$net isSpecial]} { continue }" in tcl
    assert "$eco_before($name) eq [eco_signature $net]" in tcl
    assert "clearGuides" not in tcl
    assert "detailed_route -output_drc" in tcl
    assert "extract_parasitics -ext_model_file" in tcl
    assert "write_spef" in tcl
    assert "write_db" in tcl
    assert artifacts["odb"].endswith("demo_top.eco.odb")

    if mode in ("drv", "all"):
        assert "repair_design -slew_margin" in tcl
    if mode in ("timing", "all"):
        assert "repair_timing -setup" in tcl
        assert "repair_timing -hold" in tcl
    if mode in ("leakage", "all"):
        assert "repair_timing -recover_power" in tcl
        assert "NEON_LEAKAGE_PASS_START" in tcl
    if mode in ("local_remap", "all"):
        assert "NEON_LOCAL_REMAP_START" in tcl
        assert "replace_cell" in tcl
    if mode == "local_remap":
        assert "repair_timing -setup" not in tcl


def test_generate_eco_tcl_skip_detailed_route_and_invalid_mode(tmp_path: Path) -> None:
    rdir = _make_fake_run_dir(tmp_path)
    assets = discover_run_assets(rdir, corner="ss")
    tcl, _ = generate_eco_tcl(assets, tmp_path / "out", EcoConfig(mode="drv", skip_detailed_route=True))
    assert "detailed_route" not in tcl
    assert "extract_parasitics" not in tcl

    with pytest.raises(ValueError):
        generate_eco_tcl(assets, tmp_path / "out", EcoConfig(mode="bogus"))


def test_parse_metrics_candidates_drc_and_delta(tmp_path: Path) -> None:
    before = parse_eco_phase_metrics(SAMPLE_OPENROAD_LOG, "BEFORE")
    after = parse_eco_phase_metrics(SAMPLE_OPENROAD_LOG, "AFTER")

    assert before.setup_wns_ns == pytest.approx(-1.4201)
    assert before.setup_tns_ns == pytest.approx(-5.5525)
    assert before.hold_wns_ns == pytest.approx(1.2976)
    assert before.max_slew_violations == 2
    assert before.max_cap_violations == 1
    assert before.max_fanout_violations == 0
    assert before.leakage_power_w == pytest.approx(2.983311e-07)
    assert before.instance_count == 505
    assert before.stdcell_count == 205
    assert before.cell_area_um2 == pytest.approx(5310.0)

    assert after.setup_wns_ns == pytest.approx(-0.8500)
    assert after.max_slew_violations == 0
    assert after.max_cap_violations == 0

    delta = compute_eco_delta(before, after)
    assert delta.setup_wns_ns == pytest.approx(0.5701)
    assert delta.max_slew_violations == -2
    assert delta.max_cap_violations == -1
    assert delta.leakage_power_pct is not None and delta.leakage_power_pct < 0

    cands = parse_local_remap_candidates(SAMPLE_OPENROAD_LOG)
    assert len(cands) == 2
    assert cands[0].instance == "_099_"
    assert cands[0].applied is True
    assert cands[0].target_master == "sky130_fd_sc_hd__oai21_2"
    assert cands[1].applied is False

    drc_file = tmp_path / "eco.drc.rpt"
    drc_file.write_text(
        "  violation type: Metal Spacing\n  srcs: a b\n  violation type: Short\n",
        encoding="utf-8",
    )
    assert parse_drc_violations(drc_file) == 2


def test_run_eco_mocked_openroad_post_route_and_pre_route(tmp_path: Path) -> None:
    rdir = _make_fake_run_dir(tmp_path)
    assets = discover_run_assets(rdir, corner="ss")

    fake_or = tmp_path / "fake_openroad.sh"
    fake_or.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "tcl=\"$3\"\n"
        "outdir=\"$(dirname \"$tcl\")\"\n"
        "echo odb > \"$outdir/demo_top.eco.odb\"\n"
        "touch \"$outdir/demo_top.eco.drc.rpt\"\n"
        "echo 'NEON_ECO_NETS changed=2 retained=40'\n"
        "if grep -q 'extract_parasitics' \"$tcl\"; then\n"
        "  echo spef > \"$outdir/demo_top.eco.spef\"\n"
        "fi\n"
        f"cat <<'EOF'\n{SAMPLE_OPENROAD_LOG}\nEOF\n",
        encoding="utf-8",
    )
    fake_or.chmod(fake_or.stat().st_mode | stat.S_IEXEC)

    # Full post-route extracted mode
    rep = run_eco(assets, tmp_path / "eco_full", EcoConfig(mode="all"), openroad_cmd=[str(fake_or)])
    assert rep.status == "ok"
    assert rep.measurement_kind == "post_route_extracted"
    assert rep.drc_violations == 0
    assert rep.selected_nets == 2 and rep.retained_nets == 40
    assert rep.turnaround_fraction == rep.eco_wall_s / rep.full_pnr_wall_s
    assert rep.leakage_swaps_applied == 7
    assert len(rep.local_remap_candidates) == 2
    assert rep.delta.max_slew_violations == -2
    assert rep.speedup_vs_full_pnr is not None and rep.speedup_vs_full_pnr > 0
    assert (tmp_path / "eco_full" / "demo_top.eco.json").exists()

    # Pre-route estimate mode when detailed route skipped
    rep_grt = run_eco(
        assets,
        tmp_path / "eco_grt",
        EcoConfig(mode="drv", skip_detailed_route=True),
        openroad_cmd=[str(fake_or)],
    )
    assert rep_grt.status == "ok"
    assert rep_grt.measurement_kind == "pre_route_estimate"
    assert rep_grt.turnaround_under_10pct is None

    # Same output directory, successful process exit, no newly written database.
    fake_or.write_text("#!/usr/bin/env bash\necho NEON_ECO_DONE\n")
    retry = run_eco(assets, tmp_path / "eco_full", openroad_cmd=[str(fake_or)])
    assert retry.status == "failed"
    assert retry.output_odb is retry.output_spef is retry.output_drc is None
    assert retry.speedup_vs_full_pnr is retry.turnaround_under_10pct is None
    assert "fresh" in retry.error


@pytest.mark.parametrize("elapsed,drc,changed,expected", [
    (9.99, "", 1, True),
    (10, "", 1, False),
    (11, "", 1, False),
    (1, None, 1, None),
    (1, "unexpected output", 1, None),
    (1, "violation type: spacing", 1, None),
    (1, "", 0, None),
])
def test_eco_turnaround_evidence(tmp_path, monkeypatch, elapsed, drc, changed, expected):
    from dataclasses import replace
    from types import SimpleNamespace
    from tools import neon_eco

    assets = replace(discover_run_assets(_make_fake_run_dir(tmp_path), corner="ss"),
                     full_pnr_wall_s=100)
    out = tmp_path / "audit"

    def simulate(*args, **kwargs):
        (out / "demo_top.eco.odb").write_bytes(b"odb")
        (out / "demo_top.eco.spef").write_bytes(b"spef")
        if drc is not None:
            (out / "demo_top.eco.drc.rpt").write_text(drc)
        log = f"NEON_ECO_NETS changed={changed} retained=3\nNEON_ECO_DONE\n"
        return SimpleNamespace(returncode=0, stdout=log, stderr="")

    monkeypatch.setattr(neon_eco, "subprocess", SimpleNamespace(run=simulate))
    monkeypatch.setattr(neon_eco, "time", SimpleNamespace(monotonic=iter([0, elapsed]).__next__))
    report = run_eco(assets, out, openroad_cmd=["fake"])
    assert report.turnaround_under_10pct is expected
