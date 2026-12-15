"""Unit tests for tools/neon_sim.py (Rank 5 cycle-level neonSim)."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tools.neon_sim import SimConfig, main, simulate


def test_determinism_for_fixed_seed():
    cfg = SimConfig(streams=32, context_len=512, memory_type="sram", expert_skew=0.5, seed=123)
    res_a = simulate(cfg)
    res_b = simulate(cfg)
    assert res_a == res_b

    res_other = simulate(cfg, seed=124)
    assert res_a != res_other


def test_cycle_conservation_and_reporting_fields():
    for mem in ("sram", "hbm"):
        res = simulate(streams=64, context_len=2048, clock_ghz=1.5, memory_type=mem, expert_skew=0.5, seed=42)
        breakdown_sum = (
            res.compute_cycles
            + res.weight_stall_cycles
            + res.multicast_stall_cycles
            + res.kv_stall_cycles
            + res.expert_imbalance_cycles
        )
        assert res.total_cycles == breakdown_sum
        assert res.total_cycles > 0
        assert res.compute_cycles > 0
        assert res.compute_util_pct == pytest.approx(100.0 * res.compute_cycles / res.total_cycles)
        assert res.model_kind == "cycle_level_sim"
        assert res.context_len == 2048
        assert res.streams == 64
        assert res.clock_ghz == 1.5
        assert res.memory_type == mem
        assert res.aggregate_tok_s == pytest.approx(res.streams * res.single_stream_tok_s)
        assert res.area == "unknown"
        assert res.cost == "unknown"
        assert res.power == "unknown"


def test_expert_imbalance_increases_monotonically_with_skew():
    skews = [0.0, 0.25, 0.5, 1.0, 2.0]
    imbalances = [
        simulate(streams=64, context_len=512, expert_skew=s, seed=42).expert_imbalance_cycles
        for s in skews
    ]
    assert imbalances[0] < imbalances[-1]
    assert all(a <= b for a, b in zip(imbalances, imbalances[1:]))
    assert imbalances[2] > imbalances[0]
    assert imbalances[4] > imbalances[2]

    # A single tile has no inter-tile load imbalance.
    single_tile = simulate(streams=16, context_len=128, tiles=1, expert_skew=1.5, seed=42)
    assert single_tile.expert_imbalance_cycles == 0


def test_kv_stall_increases_when_kv_banks_reduced():
    # Single stream cannot collide with another stream on KV banks.
    single = simulate(streams=1, context_len=512, kv_banks=1, seed=42)
    assert single.kv_stall_cycles == 0

    banks_list = [64, 32, 16, 8, 4, 2, 1]
    stalls = [
        simulate(streams=64, context_len=1024, kv_banks=b, seed=42).kv_stall_cycles
        for b in banks_list
    ]
    assert all(a <= b for a, b in zip(stalls, stalls[1:]))
    assert stalls[-1] > stalls[0] > 0


def test_sram_vs_hbm_and_bandwidth_scaling():
    sram = simulate(streams=64, context_len=2048, memory_type="sram", expert_skew=0.5, seed=42)
    hbm = simulate(streams=64, context_len=2048, memory_type="hbm", expert_skew=0.5, seed=42)
    assert sram.weight_stall_cycles < hbm.weight_stall_cycles
    assert sram.total_cycles < hbm.total_cycles
    assert sram.aggregate_tok_s > hbm.aggregate_tok_s

    hbm_slow = simulate(streams=64, context_len=2048, memory_type="hbm", hbm_bw_gb_s=2112.0, expert_skew=0.5, seed=42)
    hbm_fast = simulate(streams=64, context_len=2048, memory_type="hbm", hbm_bw_gb_s=8448.0, expert_skew=0.5, seed=42)
    assert hbm_slow.weight_stall_cycles > hbm.weight_stall_cycles > hbm_fast.weight_stall_cycles

    sram_slow = simulate(streams=64, context_len=2048, memory_type="sram", sram_bw_tb_s=2.0, seed=42)
    assert sram_slow.weight_stall_cycles > sram.weight_stall_cycles


def test_multicast_group_scaling():
    # Unicast (one group per tile) has zero atomic join barrier stall.
    unicast = simulate(streams=32, context_len=256, tiles=32, multicast_groups=32, seed=42)
    assert unicast.multicast_stall_cycles == 0

    grouped_1 = simulate(streams=32, context_len=256, tiles=32, multicast_groups=1, seed=42)
    grouped_8 = simulate(streams=32, context_len=256, tiles=32, multicast_groups=8, seed=42)
    assert grouped_1.multicast_stall_cycles >= grouped_8.multicast_stall_cycles > 0


def test_context_simd_and_clock_scaling():
    short = simulate(streams=32, context_len=128, seed=42)
    long = simulate(streams=32, context_len=2048, seed=42)
    assert long.compute_cycles > short.compute_cycles
    assert long.kv_stall_cycles > short.kv_stall_cycles

    vec16 = simulate(streams=32, context_len=512, simd_width=16, seed=42)
    vec64 = simulate(streams=32, context_len=512, simd_width=64, seed=42)
    assert vec64.compute_cycles < vec16.compute_cycles

    clk_1 = simulate(streams=32, context_len=512, clock_ghz=1.0, memory_type="sram", seed=42)
    clk_2 = simulate(streams=32, context_len=512, clock_ghz=2.0, memory_type="sram", seed=42)
    assert clk_2.aggregate_tok_s > clk_1.aggregate_tok_s


@pytest.mark.parametrize(
    "kwargs",
    [
        {"memory_type": "dram"},
        {"streams": 0},
        {"context_len": 0},
        {"clock_ghz": -1.0},
        {"top_k": 64, "experts": 32},
        {"expert_skew": -0.5},
        {"kv_banks": 0},
        {"multicast_groups": 0},
    ],
)
def test_validation_rejects_invalid_configs(kwargs):
    with pytest.raises(ValueError):
        simulate(**kwargs)


def test_cli_json_output(tmp_path):
    out_json = tmp_path / "neon_sim_report.json"
    rc = main(
        [
            "--streams",
            "64",
            "--context",
            "2048",
            "--clock-ghz",
            "1.5",
            "--memory",
            "sram",
            "--expert-skew",
            "0.5",
            "--seed",
            "42",
            "--json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text())
    expected = simulate(
        streams=64,
        context_len=2048,
        clock_ghz=1.5,
        memory_type="sram",
        expert_skew=0.5,
        seed=42,
    ).to_dict()
    assert data == expected

    # Also verify CLI invocation as a standalone script.
    sub_json = tmp_path / "cli_sub.json"
    proc = subprocess.run(
        [
            sys.executable,
            "tools/neon_sim.py",
            "--streams",
            "16",
            "--context",
            "256",
            "--clock-ghz",
            "1.5",
            "--memory",
            "hbm",
            "--expert-skew",
            "0.5",
            "--seed",
            "7",
            "--json",
            str(sub_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "cycle_level_sim" in proc.stdout
    sub_data = json.loads(sub_json.read_text())
    assert sub_data["model_kind"] == "cycle_level_sim"
    assert sub_data["memory_type"] == "hbm"
    assert sub_data["total_cycles"] == (
        sub_data["compute_cycles"]
        + sub_data["weight_stall_cycles"]
        + sub_data["multicast_stall_cycles"]
        + sub_data["kv_stall_cycles"]
        + sub_data["expert_imbalance_cycles"]
    )
