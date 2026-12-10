"""Cocotb + pytest testbench for rtl/top/gpt_oss_top.sv."""

from __future__ import annotations

import os
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from model.gpt_oss_top import GptOssTopModel, fp32_add_bits, fp32_to_bits

REPO_ROOT = Path(__file__).resolve().parent.parent

STATE_NAMES = {
    0: "S_IDLE",
    1: "S_LAYER_START",
    2: "S_RMSNORM_ATTN",
    3: "S_QKV_PROJ",
    4: "S_ROPE",
    5: "S_KV_UPDATE",
    6: "S_ATTN_SCORE_SOFTMAX",
    7: "S_O_PROJ",
    8: "S_RESIDUAL_1",
    9: "S_RMSNORM_MLP",
    10: "S_ROUTER_TOP4",
    11: "S_EXPERT_LOOP",
    12: "S_RESIDUAL_2",
    13: "S_NEXT_LAYER",
    14: "S_DONE",
}


async def reset_dut(dut) -> None:
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.num_layers.value = 0
    dut.token_pos_in.value = 0
    dut.gemv_req_ready.value = 1
    dut.gemv_done.value = 0
    dut.rmsnorm_in_valid.value = 0
    dut.rmsnorm_op.value = 0
    dut.rmsnorm_x_in.value = 0
    dut.rmsnorm_w_in.value = 0
    dut.rmsnorm_stage_done.value = 0
    dut.rope_in_valid.value = 0
    dut.rope_x0.value = 0
    dut.rope_x1.value = 0
    dut.rope_phi.value = 0
    dut.rope_stage_done.value = 0
    dut.kv_clear_all.value = 0
    dut.kv_layer_clear_valid.value = 0
    dut.kv_layer_clear_id.value = 0
    dut.kv_sliding_en.value = 0
    dut.kv_iter_start.value = 0
    dut.kv_iter_next.value = 0
    dut.softmax_start.value = 0
    dut.softmax_use_sink.value = 0
    dut.softmax_score_valid.value = 0
    dut.softmax_finalize.value = 0
    dut.softmax_score_in.value = 0
    dut.attn_stage_done.value = 0
    dut.router_clear.value = 0
    dut.router_in_valid.value = 0
    dut.router_in_logit.value = 0
    dut.router_in_id.value = 0
    dut.router_stage_done.value = 0
    dut.swiglu_in_valid.value = 0
    dut.swiglu_gate.value = 0
    dut.swiglu_up.value = 0
    dut.res_in_valid.value = 0
    dut.res_in_last.value = 0
    dut.res_a.value = 0
    dut.res_b.value = 0
    dut.res_out_ready.value = 1

    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_multilayer_token_pass(dut) -> None:
    """Verify a 2-layer token pass through gpt_oss_top against GptOssTopModel."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    num_layers = 2
    token_pos_in = 7
    model = GptOssTopModel()
    expected_seq = model.expected_stage_sequence(num_layers)

    dut.num_layers.value = num_layers
    dut.token_pos_in.value = token_pos_in
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    observed_seq = []
    max_cycles = 500
    a_bits = fp32_to_bits(1.25)
    b_bits = fp32_to_bits(2.5)
    expected_res_bits = fp32_add_bits(a_bits, b_bits)

    for _ in range(max_cycles):
        await RisingEdge(dut.clk)
        state = int(dut.state_out.value)
        state_name = STATE_NAMES.get(state, f"UNK_{state}")
        layer = int(dut.layer_idx.value)
        slot = int(dut.expert_slot.value)

        if state == 14:  # S_DONE
            break

        # Drive stage completions when request is asserted
        if int(dut.rmsnorm_req_valid.value):
            observed_seq.append((state_name, layer, slot))
            dut.rmsnorm_stage_done.value = 1
            await RisingEdge(dut.clk)
            dut.rmsnorm_stage_done.value = 0
        elif int(dut.gemv_req_valid.value):
            observed_seq.append((state_name, layer, slot))
            dut.gemv_done.value = 1
            await RisingEdge(dut.clk)
            dut.gemv_done.value = 0
        elif int(dut.rope_req_valid.value):
            observed_seq.append((state_name, layer, slot))
            dut.rope_stage_done.value = 1
            await RisingEdge(dut.clk)
            dut.rope_stage_done.value = 0
        elif state == 5:  # S_KV_UPDATE (auto-completes via kv_cache_ring)
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
        elif int(dut.attn_req_valid.value):
            observed_seq.append((state_name, layer, slot))
            dut.attn_stage_done.value = 1
            await RisingEdge(dut.clk)
            dut.attn_stage_done.value = 0
        elif int(dut.router_req_valid.value):
            observed_seq.append((state_name, layer, slot))
            dut.router_stage_done.value = 1
            await RisingEdge(dut.clk)
            dut.router_stage_done.value = 0
        elif int(dut.res_req_valid.value):
            observed_seq.append((state_name, layer, slot))
            dut.res_in_valid.value = 1
            dut.res_in_last.value = 1
            dut.res_a.value = a_bits
            dut.res_b.value = b_bits
            await RisingEdge(dut.clk)
            dut.res_in_valid.value = 0
            dut.res_in_last.value = 0
            # Wait 1 cycle for vec_add_fp32 registered output
            await RisingEdge(dut.clk)
            assert int(dut.res_out_valid.value) == 1
            assert int(dut.res_y.value) == expected_res_bits, (
                f"Residual mismatch: got {int(dut.res_y.value):#x}, "
                f"expected {expected_res_bits:#x}"
            )

    assert int(dut.done.value) == 1, "DUT did not reach S_DONE"
    assert int(dut.busy.value) == 0, "DUT still busy in S_DONE"
    assert int(dut.token_pos.value) == token_pos_in
    assert observed_seq == expected_seq, (
        f"Stage sequence mismatch:\n"
        f"  observed={observed_seq}\n"
        f"  expected={expected_seq}"
    )


def test_gpt_oss_top() -> None:
    try:
        from cocotb_tools.runner import get_runner
    except ImportError:
        from cocotb.runner import get_runner

    sim = os.getenv("SIM", "verilator")
    runner = get_runner(sim)

    sources = [
        REPO_ROOT / "rtl/ctrl/layer_sequencer.sv",
        REPO_ROOT / "rtl/norm/vec_add_fp32.sv",
        REPO_ROOT / "rtl/norm/rmsnorm_lut.sv",
        REPO_ROOT / "rtl/attn/rope_yarn.sv",
        REPO_ROOT / "rtl/attn/online_softmax_sink.sv",
        REPO_ROOT / "rtl/attn/kv_cache_ring.sv",
        REPO_ROOT / "rtl/moe/router_top4.sv",
        REPO_ROOT / "rtl/act/swiglu_pwl64.sv",
        REPO_ROOT / "rtl/top/gpt_oss_top.sv",
    ]

    build_args = ["-Wall", "-Wno-TIMESCALEMOD", "-Wno-SYNCASYNCNET"] if sim == "verilator" else []

    runner.build(
        sources=sources,
        hdl_toplevel="gpt_oss_top",
        build_dir=str(REPO_ROOT / "build" / "gpt_oss_top"),
        build_args=build_args,
        always=True,
    )
    runner.test(
        hdl_toplevel="gpt_oss_top",
        test_module="tb.test_gpt_oss_top",
    )
