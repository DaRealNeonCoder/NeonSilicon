"""Unit and CLI tests for tools/neon_power_thermal.py (Rank 9 power & electro-thermal analyzer)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from tools.neon_power_thermal import (
    PDKS,
    PowerThermalConfig,
    analyze,
    load_sim_json,
    main,
)
from tools.neon_sim import simulate


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_power_thermal.py"

REQUIRED_JSON_KEYS = {
    "model_kind",
    "pdk",
    "clock_ghz",
    "sustained_clock_ghz",
    "thermal_throttled",
    "thermal_runaway",
    "dynamic_logic_w",
    "sram_dynamic_w",
    "hbm_w",
    "leakage_w",
    "total_power_w",
    "power_density_w_per_mm2",
    "steady_state_tj_c",
    "energy_per_token_mj",
    "tok_per_s_per_w",
}


def test_electro_thermal_convergence_and_self_consistency():
    for mem in ("sram", "hbm"):
        res = analyze(
            pdk="asap7",
            clock_ghz=1.5,
            streams=64,
            context_len=2048,
            memory_type=mem,
            compute_util_pct=70.0,
            r_theta_ja=0.25,
            t_amb_c=45.0,
            t_j_max_c=105.0,
            tdp_w=300.0,
        )
        assert res.model_kind == "proxy_electro_thermal"
        assert res.thermal_runaway is False
        assert res.thermal_throttled is False
        assert res.sustained_clock_ghz == pytest.approx(1.5)

        expected_total = res.dynamic_logic_w + res.sram_dynamic_w + res.hbm_w + res.leakage_w
        assert res.total_power_w == pytest.approx(expected_total, rel=1e-9)
        assert res.steady_state_tj_c == pytest.approx(
            res.t_amb_c + res.total_power_w * res.r_theta_ja,
            rel=1e-6,
            abs=1e-5,
        )
        expected_leak = res.p_leak_25c_w * math.exp(res.beta_per_c * (res.steady_state_tj_c - 25.0))
        assert res.leakage_w == pytest.approx(expected_leak, rel=1e-6)
        assert res.power_density_w_per_mm2 == pytest.approx(res.total_power_w / res.die_area_mm2, rel=1e-9)
        assert res.energy_per_token_mj * res.tok_per_s_per_w == pytest.approx(1000.0, rel=1e-9)

        if mem == "sram":
            assert res.hbm_w == 0.0
            assert res.sram_dynamic_w > 0.0
        else:
            assert res.hbm_w > 0.0


def test_thermal_runaway_detection():
    # High thermal resistance triggers electro-thermal runaway (T_j > 200 C or divergence).
    runaway_r = analyze(
        pdk="asap7",
        clock_ghz=1.5,
        streams=64,
        context_len=2048,
        memory_type="sram",
        compute_util_pct=75.0,
        r_theta_ja=1.5,
        t_amb_c=45.0,
    )
    assert runaway_r.thermal_runaway is True
    assert runaway_r.thermal_throttled is True
    assert runaway_r.steady_state_tj_c > 200.0
    assert math.isfinite(runaway_r.steady_state_tj_c)
    assert math.isfinite(runaway_r.total_power_w)
    assert runaway_r.sustained_clock_ghz < runaway_r.clock_ghz

    # Ambient above 200 C immediately triggers runaway.
    runaway_amb = analyze(
        pdk="asap7",
        clock_ghz=1.0,
        compute_util_pct=50.0,
        t_amb_c=205.0,
        t_j_max_c=105.0,
    )
    assert runaway_amb.thermal_runaway is True
    assert runaway_amb.sustained_clock_ghz == 0.0


def test_monotonic_tj_with_r_theta_ja_and_clock_ghz():
    r_values = [0.05, 0.10, 0.20, 0.30, 0.40]
    r_results = [
        analyze(
            pdk="asap7",
            clock_ghz=1.5,
            streams=64,
            context_len=1024,
            memory_type="sram",
            compute_util_pct=70.0,
            r_theta_ja=r,
            tdp_w=500.0,
            t_j_max_c=180.0,
        )
        for r in r_values
    ]
    assert all(not r.thermal_runaway for r in r_results)
    for prev, curr in zip(r_results, r_results[1:]):
        assert curr.steady_state_tj_c > prev.steady_state_tj_c
        assert curr.leakage_w > prev.leakage_w
        assert curr.total_power_w > prev.total_power_w

    clocks = [0.5, 1.0, 1.5, 2.0, 2.5]
    clk_results = [
        analyze(
            pdk="asap7",
            clock_ghz=f,
            streams=64,
            context_len=1024,
            memory_type="sram",
            compute_util_pct=70.0,
            r_theta_ja=0.20,
            tdp_w=500.0,
            t_j_max_c=180.0,
        )
        for f in clocks
    ]
    assert all(not r.thermal_runaway for r in clk_results)
    for prev, curr in zip(clk_results, clk_results[1:]):
        assert curr.steady_state_tj_c > prev.steady_state_tj_c
        assert curr.dynamic_logic_w > prev.dynamic_logic_w
        assert curr.sram_dynamic_w > prev.sram_dynamic_w
        assert curr.total_power_w > prev.total_power_w


def test_dynamic_logic_power_proportionality_and_pdk_scaling():
    base = analyze(pdk="asap7", clock_ghz=1.0, compute_util_pct=40.0, alpha=0.20)
    dbl_util = analyze(pdk="asap7", clock_ghz=1.0, compute_util_pct=80.0, alpha=0.20)
    dbl_alpha = analyze(pdk="asap7", clock_ghz=1.0, compute_util_pct=40.0, alpha=0.40)
    dbl_clk = analyze(pdk="asap7", clock_ghz=2.0, compute_util_pct=40.0, alpha=0.20)

    assert dbl_util.dynamic_logic_w == pytest.approx(2.0 * base.dynamic_logic_w, rel=1e-9)
    assert dbl_alpha.dynamic_logic_w == pytest.approx(2.0 * base.dynamic_logic_w, rel=1e-9)
    assert dbl_clk.dynamic_logic_w == pytest.approx(2.0 * base.dynamic_logic_w, rel=1e-9)

    sky = analyze(pdk="sky130", clock_ghz=0.05, compute_util_pct=60.0)
    asap = analyze(pdk="asap7", clock_ghz=0.05, compute_util_pct=60.0)
    assert PDKS["sky130"].vdd_v > PDKS["asap7"].vdd_v
    assert sky.dynamic_logic_w > asap.dynamic_logic_w


def test_sustained_clock_and_thermal_throttling_tdp_and_tj_max():
    # Unthrottled baseline
    base = analyze(
        pdk="asap7",
        clock_ghz=1.5,
        streams=64,
        context_len=1024,
        memory_type="sram",
        compute_util_pct=70.0,
        tdp_w=500.0,
        t_j_max_c=120.0,
        r_theta_ja=0.25,
    )
    assert base.thermal_throttled is False
    assert base.sustained_clock_ghz == pytest.approx(base.clock_ghz)
    assert base.sustained_tj_c <= base.t_j_max_c
    assert base.sustained_total_power_w <= base.tdp_w

    # Tight TDP triggers throttling and brings sustained_total_power_w <= tdp_w
    tight_tdp = base.total_power_w * 0.65
    throttled_tdp = analyze(
        pdk="asap7",
        clock_ghz=1.5,
        streams=64,
        context_len=1024,
        memory_type="sram",
        compute_util_pct=70.0,
        tdp_w=tight_tdp,
        t_j_max_c=120.0,
        r_theta_ja=0.25,
    )
    assert throttled_tdp.thermal_throttled is True
    assert 0.0 < throttled_tdp.sustained_clock_ghz < throttled_tdp.clock_ghz
    assert throttled_tdp.sustained_total_power_w <= tight_tdp + 1e-6
    assert throttled_tdp.sustained_total_power_w == pytest.approx(tight_tdp, rel=1e-3)
    assert throttled_tdp.sustained_tj_c <= 120.0

    # Tight Tj_max triggers throttling and brings sustained_tj_c <= t_j_max_c
    tight_tj = (base.t_amb_c + base.steady_state_tj_c) * 0.5
    throttled_tj = analyze(
        pdk="asap7",
        clock_ghz=1.5,
        streams=64,
        context_len=1024,
        memory_type="sram",
        compute_util_pct=70.0,
        tdp_w=500.0,
        t_j_max_c=tight_tj,
        r_theta_ja=0.25,
    )
    assert throttled_tj.thermal_throttled is True
    assert 0.0 < throttled_tj.sustained_clock_ghz < throttled_tj.clock_ghz
    assert throttled_tj.sustained_tj_c <= tight_tj + 1e-6
    assert throttled_tj.sustained_tj_c == pytest.approx(tight_tj, rel=1e-3)
    assert throttled_tj.sustained_total_power_w <= 500.0

    # Impossible TDP below static leakage clamps sustained_clock_ghz to 0.0
    zero_clk = analyze(
        pdk="asap7",
        clock_ghz=1.5,
        compute_util_pct=70.0,
        tdp_w=0.05,
        t_j_max_c=105.0,
    )
    assert zero_clk.thermal_throttled is True
    assert zero_clk.sustained_clock_ghz == 0.0


def test_sim_json_ingestion_and_cli_json_output(tmp_path: Path):
    for mem in ("sram", "hbm"):
        sim_res = simulate(streams=32, context_len=512, clock_ghz=1.5, memory_type=mem, expert_skew=0.5, seed=7)
        sim_json_path = tmp_path / f"sim_{mem}.json"
        sim_json_path.write_text(json.dumps(sim_res.to_dict(), indent=2) + "\n", encoding="utf-8")

        loaded = load_sim_json(sim_json_path)
        assert loaded["model_kind"] == "cycle_level_sim"

        out_json_path = tmp_path / f"pwr_{mem}.json"
        rc = main(
            [
                "--sim-json",
                str(sim_json_path),
                "--pdk",
                "asap7",
                "--die-area-mm2",
                "450.0",
                "--tdp-w",
                "250.0",
                "--r-theta-ja",
                "0.22",
                "--t-amb-c",
                "40.0",
                "--t-j-max-c",
                "105.0",
                "--alpha",
                "0.25",
                "--json",
                str(out_json_path),
            ]
        )
        assert rc == 0
        assert out_json_path.exists()
        payload = json.loads(out_json_path.read_text(encoding="utf-8"))
        assert REQUIRED_JSON_KEYS.issubset(payload.keys())
        assert payload["model_kind"] == "proxy_electro_thermal"
        assert payload["pdk"] == "asap7"
        assert payload["memory_type"] == mem
        assert payload["streams"] == 32
        assert payload["context_len"] == 512
        assert payload["clock_ghz"] == pytest.approx(1.5)
        assert payload["compute_util_pct"] == pytest.approx(sim_res.compute_util_pct)
        assert payload["power_density_w_per_mm2"] == pytest.approx(payload["total_power_w"] / 450.0)
        assert payload["sustained_clock_ghz"] <= payload["clock_ghz"]

    # Verify --clock-ghz override on top of --sim-json scales clock & throughput cleanly.
    sim_json_path = tmp_path / "sim_sram.json"
    sim_data = load_sim_json(sim_json_path)
    base_from_sim = analyze(clock_ghz=1.5, streams=32, context_len=512, memory_type="sram", sim_data=sim_data)
    scaled_from_sim = analyze(clock_ghz=3.0, streams=32, context_len=512, memory_type="sram", sim_data=sim_data)
    assert scaled_from_sim.aggregate_tok_s == pytest.approx(2.0 * base_from_sim.aggregate_tok_s, rel=1e-9)
    assert scaled_from_sim.dynamic_logic_w == pytest.approx(2.0 * base_from_sim.dynamic_logic_w, rel=1e-9)

    # Verify standalone CLI execution via subprocess without --sim-json.
    cli_json = tmp_path / "cli_direct.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--pdk",
            "sky130",
            "--clock-ghz",
            "0.05",
            "--streams",
            "16",
            "--context",
            "256",
            "--memory",
            "sram",
            "--compute-util-pct",
            "65.0",
            "--die-area-mm2",
            "600.0",
            "--tdp-w",
            "250.0",
            "--r-theta-ja",
            "0.25",
            "--t-amb-c",
            "35.0",
            "--t-j-max-c",
            "105.0",
            "--alpha",
            "0.25",
            "--json",
            str(cli_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "proxy_electro_thermal" in proc.stdout
    cli_data = json.loads(cli_json.read_text(encoding="utf-8"))
    assert REQUIRED_JSON_KEYS.issubset(cli_data.keys())
    assert cli_data["model_kind"] == "proxy_electro_thermal"
    assert cli_data["pdk"] == "sky130"
    assert cli_data["clock_ghz"] == pytest.approx(0.05)
    assert cli_data["sustained_clock_ghz"] <= cli_data["clock_ghz"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pdk": "gf180"},
        {"memory_type": "dram"},
        {"streams": 0},
        {"context_len": 0},
        {"clock_ghz": 0.0},
        {"clock_ghz": -1.0},
        {"compute_util_pct": 0.0},
        {"compute_util_pct": 105.0},
        {"die_area_mm2": -10.0},
        {"tdp_w": 0.0},
        {"r_theta_ja": 0.0},
        {"t_j_max_c": -5.0},
        {"alpha": 0.0},
    ],
)
def test_validation_rejects_invalid_configs(kwargs):
    with pytest.raises(ValueError):
        PowerThermalConfig(**kwargs).validate()


def test_load_sim_json_rejects_malformed(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_sim_json(bad)
