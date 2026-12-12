"""Regression checks for the single-stream SRAM comparison."""

import pytest

from tools.perf_sim import MEM_CONFIGS, NODES, SRAM, ModelConfig, simulate, sram_swiglu_cycles


def run_sram(lanes=16, stream=False, seq_len=512):
    return simulate(ModelConfig(), NODES["n5"], SRAM, seq_len, all_mxfp4=True,
                    scalar_lanes=lanes, sram_stream=stream)


@pytest.mark.parametrize("lanes,end_cycle", [(16, 419), (64, 386)])
def test_stream_matches_tile_schedule(lanes, end_cycle):
    # Gate/up projections already cost 367.2 cycles in the original roofline.
    # Include all cycles up to and including the last RTL activation write.
    assert 367.2 + sram_swiglu_cycles(lanes) == pytest.approx(end_cycle)


def test_sram_comparison():
    base = run_sram()
    assert base.total_tok_s == pytest.approx(9931.3, abs=0.05)
    for lanes, rate in [(16, 10812.4), (64, 12513.1)]:
        result = run_sram(lanes, True)
        assert result.total_tok_s == pytest.approx(rate, abs=0.05)
        assert result.mem_ms == base.mem_ms
        assert result.gemv_ms == base.gemv_ms
        # Widening SIMD must not accelerate the separate attention engine.
        extra = run_sram(lanes, True, 4096).vec_ms - result.vec_ms
        assert extra == pytest.approx(run_sram(seq_len=4096).vec_ms - base.vec_ms)


def test_stream_rejects_unmodeled_hardware():
    with pytest.raises(ValueError):
        run_sram(32, True)
    with pytest.raises(ValueError):
        simulate(ModelConfig(), NODES["n5"], MEM_CONFIGS[0], all_mxfp4=True, sram_stream=True)
