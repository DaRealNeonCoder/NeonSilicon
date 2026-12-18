"""End-to-end unit and CLI tests for tools/neon_flow.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.neon_flow import run_flow


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_flow.py"

SUMMARY_HEADLINE_KEYS = {
    "pdk",
    "die_area_um2",
    "overlap_count",
    "aggregate_tok_s",
    "compute_util_pct",
    "total_power_w",
    "steady_state_tj_c",
    "sustained_clock_ghz",
    "top_bottlenecks",
    "artifacts",
}

REQUIRED_ARTIFACT_KEYS = {
    "lef",
    "lib",
    "sv",
    "sram_macro_json",
    "place_macros_tcl",
    "floorplan_json",
    "trace_jsonl",
    "trace_analysis_json",
    "sim_json",
    "power_json",
    "bundle_json",
    "dashboard_html",
    "flow_summary_json",
}


def _load_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


@pytest.mark.parametrize(
    ("pdk", "memory", "clock_ghz"),
    [
        ("asap7", "sram", 1.5),
        ("sky130", "hbm", 0.4),
    ],
)
def test_run_flow_end_to_end(
    tmp_path: Path,
    pdk: str,
    memory: str,
    clock_ghz: float,
) -> None:
    out_dir = tmp_path / f"run_{pdk}_{memory}"
    summary = run_flow(
        design="neongrid_top",
        pdk=pdk,
        streams=16,
        context=512,
        clock_ghz=clock_ghz,
        memory=memory,
        out_dir=out_dir,
        num_macros=8,
        macro_depth=1024,
        macro_width=128,
        compute_area_um2=250000.0,
        expert_skew=0.5,
        trace_steps=4,
        trace_layers=4,
        seed=42,
    )

    assert SUMMARY_HEADLINE_KEYS.issubset(summary.keys())
    assert summary["pdk"] == pdk
    assert summary["memory"] == memory
    assert summary["overlap_count"] == 0
    assert summary["die_area_um2"] > 0.0
    assert summary["aggregate_tok_s"] > 0.0
    assert 0.0 < summary["compute_util_pct"] <= 100.0
    assert summary["total_power_w"] > 0.0
    assert summary["steady_state_tj_c"] > 0.0
    assert 0.0 <= summary["sustained_clock_ghz"] <= clock_ghz
    assert isinstance(summary["top_bottlenecks"], list)

    artifacts = summary["artifacts"]
    assert REQUIRED_ARTIFACT_KEYS.issubset(artifacts.keys())
    for key in REQUIRED_ARTIFACT_KEYS:
        artifact_path = Path(artifacts[key])
        assert artifact_path.is_file(), f"Missing artifact {key}: {artifact_path}"
        assert artifact_path.stat().st_size > 0

    macro_name = "neongrid_top_sram_1024x128"
    assert Path(artifacts["lef"]) == out_dir / "macros" / f"{macro_name}.lef"
    assert Path(artifacts["lib"]) == out_dir / "macros" / f"{macro_name}.lib"
    assert Path(artifacts["sv"]) == out_dir / "macros" / f"{macro_name}.sv"
    assert Path(artifacts["place_macros_tcl"]) == out_dir / "floorplan" / "place_macros.tcl"
    assert Path(artifacts["trace_jsonl"]) == out_dir / "trace" / "trace.jsonl"
    assert Path(artifacts["sim_json"]) == out_dir / "sim.json"
    assert Path(artifacts["power_json"]) == out_dir / "power.json"
    assert Path(artifacts["dashboard_html"]) == out_dir / "dashboard.html"
    assert Path(artifacts["flow_summary_json"]) == out_dir / "flow_summary.json"

    macro_json = _load_json(Path(artifacts["sram_macro_json"]))
    assert macro_json["pdk"] == pdk
    assert macro_json["macro_name"] == macro_name
    assert macro_json["width_um"] > 0.0 and macro_json["height_um"] > 0.0

    floorplan_json = _load_json(Path(artifacts["floorplan_json"]))
    assert floorplan_json["pdk"] == pdk
    assert floorplan_json["overlap_count"] == 0
    assert floorplan_json["num_macros"] == 8
    assert len(floorplan_json["macros"]) == 8

    trace_lines = [
        json.loads(line)
        for line in Path(artifacts["trace_jsonl"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(trace_lines) == 16  # 4 steps * 4 layers

    trace_analysis = _load_json(Path(artifacts["trace_analysis_json"]))
    assert trace_analysis["total_tokens"] == 16 * 16
    assert "gini_imbalance" in trace_analysis
    assert "kv_bank_collision_rate" in trace_analysis

    sim_json = _load_json(Path(artifacts["sim_json"]))
    assert sim_json["memory_type"] == memory
    assert sim_json["streams"] == 16
    assert sim_json["context_len"] == 512
    assert sim_json["total_cycles"] > 0

    power_json = _load_json(Path(artifacts["power_json"]))
    assert power_json["pdk"] == pdk
    assert power_json["memory_type"] == memory
    assert power_json["die_area_mm2"] == pytest.approx(floorplan_json["die_area_um2"] / 1e6)

    bundle_json = _load_json(Path(artifacts["bundle_json"]))
    assert {"pnr", "sim", "power", "bottlenecks"}.issubset(bundle_json.keys())
    assert bundle_json["pnr"]["die_area_um2"] == floorplan_json["die_area_um2"]

    dashboard_text = Path(artifacts["dashboard_html"]).read_text(encoding="utf-8")
    assert "<!doctype html>" in dashboard_text.lower()
    assert 'id="report-data"' in dashboard_text

    summary_disk = _load_json(Path(artifacts["flow_summary_json"]))
    assert summary_disk == summary


def test_cli_subprocess_execution(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--design",
        "neon_cli_chip",
        "--pdk",
        "asap7",
        "--streams",
        "8",
        "--context",
        "256",
        "--clock-ghz",
        "1.2",
        "--memory",
        "sram",
        "--num-macros",
        "4",
        "--macro-depth",
        "512",
        "--macro-width",
        "64",
        "--compute-area-um2",
        "120000",
        "--expert-skew",
        "0.75",
        "--trace-steps",
        "2",
        "--trace-layers",
        "3",
        "--seed",
        "7",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "neonFlow | neon_cli_chip | asap7 | sram" in proc.stdout

    summary_path = out_dir / "flow_summary.json"
    assert summary_path.is_file()
    summary = _load_json(summary_path)
    assert summary["pdk"] == "asap7"
    assert summary["overlap_count"] == 0
    assert (out_dir / "macros" / "neon_cli_chip_sram_512x64.lef").is_file()
    assert (out_dir / "macros" / "neon_cli_chip_sram_512x64.lib").is_file()
    assert (out_dir / "macros" / "neon_cli_chip_sram_512x64.sv").is_file()
    assert (out_dir / "floorplan" / "place_macros.tcl").is_file()
    assert (out_dir / "trace" / "trace.jsonl").is_file()
    assert (out_dir / "sim.json").is_file()
    assert (out_dir / "power.json").is_file()
    assert (out_dir / "dashboard.html").is_file()


def test_neon_flow_extended_stages(tmp_path: Path) -> None:
    """Verify optional extended EDA stages (synth_opt, chiplet, perfetto, overnight)."""
    out_dir = tmp_path / "flow_ext"
    summary = run_flow(
        design="grid_acc",
        pdk="asap7",
        streams=16,
        context=512,
        clock_ghz=1.5,
        memory="sram",
        out_dir=out_dir,
        enable_synth_opt=True,
        synth_mode="surrogate",
        enable_chiplet=True,
        enable_perfetto=True,
        enable_overnight=True,
    )
    artifacts = summary["artifacts"]
    for key in (
        "synth_opt_json",
        "chiplet_json",
        "perfetto_trace_json",
        "overnight_manifest_json",
    ):
        assert key in artifacts
        assert Path(artifacts[key]).is_file()
    assert summary["synth_best_delay_ps"] > 0.0
    assert summary["synth_measurement_kind"] == "analytical_proxy"
    assert summary["chiplet_peak_temp_c"] > 0.0
    assert summary["overnight_completed_trials"] == 4
