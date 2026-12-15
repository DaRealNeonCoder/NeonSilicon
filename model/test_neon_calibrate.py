"""Unit and CLI tests for tools/neon_calibrate.py (Implementation Step 5)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.neon_calibrate import (
    WorkloadReference,
    calibrate_workloads,
    default_workload_references,
    fit_calibration_factors,
    format_markdown_table,
    load_references,
    main,
)
from tools.neon_sim import SimConfig, simulate


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_calibrate.py"


def _reduced_cfg(**overrides) -> SimConfig:
    params = {
        "layers": 2,
        "hidden": 256,
        "d_ff": 256,
        "experts": 8,
        "top_k": 2,
        "kv_heads": 4,
        "q_heads": 16,
        "head_dim": 32,
        "vocab_size": 4096,
        "tiles": 16,
        "simd_width": 16,
        "clock_ghz": 1.5,
        "seed": 42,
    }
    params.update(overrides)
    return SimConfig(**params)


def test_workload_reference_validation_and_roundtrip():
    ref = WorkloadReference(
        name="sram_small",
        config={"streams": 4, "context_len": 128, "layers": 2, "hidden": 256, "d_ff": 256, "experts": 8, "top_k": 2, "tiles": 16},
        rtl_cycles=2000,
        rtl_stall_cycles=300,
        source="verilator_rtl",
    )
    assert isinstance(ref.config, SimConfig)
    roundtrip = WorkloadReference.from_dict(ref.to_dict())
    assert roundtrip == ref

    alt = WorkloadReference.from_dict(
        {
            "name": "trace_case",
            "sim_params": {"streams": 8, "context_len": 256, "memory_type": "hbm"},
            "rtl_cycles": 50000,
            "source": "trace_replay",
        }
    )
    assert alt.config.streams == 8
    assert alt.config.memory_type == "hbm"
    assert alt.rtl_stall_cycles is None
    assert alt.source == "trace_replay"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "config": _reduced_cfg(), "rtl_cycles": 100},
        {"name": "   ", "config": _reduced_cfg(), "rtl_cycles": 100},
        {"name": "ok", "config": _reduced_cfg(), "rtl_cycles": 0},
        {"name": "ok", "config": _reduced_cfg(), "rtl_cycles": True},
        {"name": "ok", "config": _reduced_cfg(), "rtl_cycles": 100, "rtl_stall_cycles": -1},
        {"name": "ok", "config": _reduced_cfg(), "rtl_cycles": 100, "rtl_stall_cycles": 101},
        {"name": "ok", "config": _reduced_cfg(), "rtl_cycles": 100, "source": ""},
        {"name": "ok", "config": {"memory_type": "dram"}, "rtl_cycles": 100},
    ],
)
def test_workload_reference_rejects_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        WorkloadReference(**kwargs)


def test_default_suite_and_calibrate_workloads_metrics():
    refs = default_workload_references()
    assert len(refs) == 4
    assert {r.source for r in refs} == {"verilator_rtl", "trace_replay"}
    assert {r.config.memory_type for r in refs} == {"sram", "hbm"}

    report = calibrate_workloads(refs)
    assert report["num_workloads"] == 4
    assert report["tolerance_pct"] == 15.0
    assert report["all_within_tolerance"] is True
    assert report["pass_count"] == 4
    assert report["area"] == "unknown"
    assert report["cost"] == "unknown"
    assert report["power"] == "unknown"

    rel_errors = []
    for ref, row in zip(refs, report["workloads"]):
        sim_res = simulate(ref.config)
        assert row["name"] == ref.name
        assert row["source"] == ref.source
        assert row["predicted_cycles"] == sim_res.total_cycles
        assert row["reference_cycles"] == ref.rtl_cycles
        assert row["abs_error_cycles"] == abs(sim_res.total_cycles - ref.rtl_cycles)
        expected_rel = 100.0 * row["abs_error_cycles"] / ref.rtl_cycles
        assert row["rel_error_pct"] == pytest.approx(expected_rel)
        assert row["within_tolerance"] is True
        assert (
            row["predicted_compute_cycles"] + row["predicted_stall_cycles"]
            == row["predicted_cycles"]
        )
        assert row["stall_abs_error_cycles"] is not None
        assert row["stall_rel_error_pct"] is not None
        rel_errors.append(expected_rel)

    assert report["mape_pct"] == pytest.approx(sum(rel_errors) / len(rel_errors))
    assert report["max_rel_error_pct"] == pytest.approx(max(rel_errors))

    # Tightening tolerance flips pass/fail deterministically.
    strict = calibrate_workloads(refs, tolerance_pct=5.5)
    assert strict["all_within_tolerance"] is False
    assert strict["pass_count"] < 4
    assert any(not w["within_tolerance"] for w in strict["workloads"])


def test_fit_calibration_factors_recovers_linear_scales():
    true_compute_scale = 1.25
    true_stall_scale = 0.75
    configs = [
        ("sram_1s", _reduced_cfg(streams=1, context_len=128, memory_type="sram", expert_skew=0.0), "verilator_rtl"),
        ("sram_16s_skew", _reduced_cfg(streams=16, context_len=256, memory_type="sram", kv_banks=2, multicast_groups=1, expert_skew=1.0), "trace_replay"),
        ("hbm_1s", _reduced_cfg(streams=1, context_len=128, memory_type="hbm", expert_skew=0.0), "verilator_rtl"),
        ("hbm_32s", _reduced_cfg(streams=32, context_len=512, memory_type="hbm", kv_banks=8, expert_skew=0.5), "trace_replay"),
    ]

    refs = []
    for name, cfg, source in configs:
        sim_res = simulate(cfg)
        stall = sim_res.total_cycles - sim_res.compute_cycles
        rtl_cycles = int(round(true_compute_scale * sim_res.compute_cycles + true_stall_scale * stall))
        refs.append(WorkloadReference(name=name, config=cfg, rtl_cycles=rtl_cycles, source=source))

    fit = fit_calibration_factors(refs)
    assert fit["compute_scale"] == pytest.approx(true_compute_scale, rel=1e-3)
    assert fit["stall_scale"] == pytest.approx(true_stall_scale, rel=1e-3)
    assert fit["pre_calibration_mape_pct"] > 5.0
    assert fit["post_calibration_mape_pct"] < 0.05
    assert fit["post_calibration_mape_pct"] < fit["pre_calibration_mape_pct"]

    rechecked = calibrate_workloads(
        refs,
        compute_scale=fit["compute_scale"],
        stall_scale=fit["stall_scale"],
    )
    assert rechecked["mape_pct"] == pytest.approx(fit["post_calibration_mape_pct"])
    assert rechecked["all_within_tolerance"] is True


def test_fit_calibration_factors_edge_cases():
    with pytest.raises(ValueError):
        calibrate_workloads([])
    with pytest.raises(ValueError):
        fit_calibration_factors([])

    # Single-workload collinear fit uses uniform scale factor.
    cfg = _reduced_cfg(streams=2, context_len=128, memory_type="sram")
    sim_res = simulate(cfg)
    single_ref = [
        WorkloadReference(
            name="single",
            config=cfg,
            rtl_cycles=int(round(1.2 * sim_res.total_cycles)),
            source="verilator_rtl",
        )
    ]
    single_fit = fit_calibration_factors(single_ref)
    assert single_fit["compute_scale"] == pytest.approx(single_fit["stall_scale"])
    assert single_fit["post_calibration_mape_pct"] < 0.1

    # Zero-stall workload (1 tile, 1 multicast group, 1 stream, SRAM).
    zero_stall_cfg = _reduced_cfg(
        streams=1,
        context_len=64,
        memory_type="sram",
        tiles=1,
        multicast_groups=1,
        kv_banks=1,
        expert_skew=0.0,
    )
    zs_sim = simulate(zero_stall_cfg)
    assert zs_sim.total_cycles == zs_sim.compute_cycles
    zs_ref = [
        WorkloadReference(
            name="zero_stall",
            config=zero_stall_cfg,
            rtl_cycles=int(round(1.1 * zs_sim.compute_cycles)),
            rtl_stall_cycles=0,
            source="verilator_rtl",
        )
    ]
    zs_fit = fit_calibration_factors(zs_ref)
    assert zs_fit["stall_scale"] == 1.0
    assert zs_fit["compute_scale"] == pytest.approx(1.1, rel=1e-3)
    assert zs_fit["post_calibration_mape_pct"] < 0.1

    # Non-negativity guard when unconstrained OLS would yield a negative coefficient.
    sram_cfg = _reduced_cfg(streams=16, context_len=256, memory_type="sram", expert_skew=0.8)
    hbm_cfg = _reduced_cfg(streams=1, context_len=128, memory_type="hbm")
    adv_refs = [
        WorkloadReference(name="hi_c", config=sram_cfg, rtl_cycles=50000, source="verilator_rtl"),
        WorkloadReference(name="hi_s", config=hbm_cfg, rtl_cycles=500, source="verilator_rtl"),
    ]
    adv_fit = fit_calibration_factors(adv_refs)
    assert adv_fit["compute_scale"] >= 0.0
    assert adv_fit["stall_scale"] >= 0.0


def test_format_markdown_table_for_report_and_fit():
    refs = default_workload_references()
    report = calibrate_workloads(refs)
    md_report = format_markdown_table(report)
    assert "| Workload | Source | Mem |" in md_report
    for ref in refs:
        assert ref.name in md_report
        assert ref.source in md_report
    assert "PASS" in md_report
    assert "MAPE =" in md_report
    assert "Area: unknown | Cost: unknown | Power: unknown" in md_report

    fit = fit_calibration_factors(refs)
    md_fit = format_markdown_table(fit)
    assert "Calibration Fit:" in md_fit
    assert "compute_scale=" in md_fit
    assert "stall_scale=" in md_fit


def test_load_references_and_cli_default_and_custom(tmp_path: Path):
    out_json = tmp_path / "default_cal.json"
    out_md = tmp_path / "default_cal.md"
    rc = main(["--json", str(out_json), "--md", str(out_md)])
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["num_workloads"] == 4
    assert payload["all_within_tolerance"] is True
    assert payload["calibration"]["post_calibration_mape_pct"] < payload["mape_pct"]
    assert "## neonSim Calibration Report" in out_md.read_text(encoding="utf-8")

    # Custom input file via {"references": [...]} and standalone subprocess CLI.
    custom_refs = [ref.to_dict() for ref in default_workload_references()[:2]]
    refs_path = tmp_path / "refs.json"
    refs_path.write_text(json.dumps({"references": custom_refs}, indent=2), encoding="utf-8")
    loaded = load_references(refs_path)
    assert len(loaded) == 2

    sub_json = tmp_path / "sub_cal.json"
    sub_md = tmp_path / "sub_cal.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--input",
            str(refs_path),
            "--json",
            str(sub_json),
            "--md",
            str(sub_md),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "neonSim Calibration Report" in proc.stdout
    sub_payload = json.loads(sub_json.read_text(encoding="utf-8"))
    assert sub_payload["num_workloads"] == 2
    assert sub_md.read_text(encoding="utf-8") == proc.stdout
