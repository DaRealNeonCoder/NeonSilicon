"""Cocotb + pytest testbench for rtl/top/gpt_oss_soc.sv."""

from __future__ import annotations

import os
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

from model.gpt_oss_soc import GptOssSocModel, SocAddrMap
from model.gpt_oss_top import fp32_add_bits, fp32_to_bits
from model.sdram import SdramChip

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


class SocHarness:
    def __init__(self, dut) -> None:
        self.dut = dut
        self.chip = SdramChip()
        self.mem_words: dict[int, int] = {}
        self.observed_dots: list[tuple[int, int]] = []

    def write_backing_word(self, byte_addr: int, word: int) -> None:
        word_addr = byte_addr & ~0x3
        word &= 0xFFFFFFFF
        self.mem_words[word_addr] = word
        w = word_addr >> 2
        col_w = w & 0xFF
        bank = (w >> 8) & 0x3
        row = (w >> 10) & 0x1FFF
        self.chip.mem[(bank, row, (col_w << 1) | 0)] = word & 0xFFFF
        self.chip.mem[(bank, row, (col_w << 1) | 1)] = (word >> 16) & 0xFFFF

    def read_backing_word(self, byte_addr: int) -> int:
        return self.mem_words.get(byte_addr & ~0x3, 0)

    async def step_sdram(self) -> None:
        await FallingEdge(self.dut.clk)
        d = self.dut
        cmd = int(d.sdram_cmd.value)
        ba = int(d.sdram_ba.value)
        a = int(d.sdram_a.value)
        dqm = int(d.sdram_dqm.value)
        dq_in = int(d.sdram_dq_out.value) if int(d.sdram_dq_oe.value) else 0
        dq = self.chip.step(cmd, ba=ba, a=a, dqm=dqm, dq_in=dq_in)
        d.sdram_dq_in.value = dq if dq is not None else 0
        if int(d.rst_n.value) == 1 and int(d.gemv_dot_valid.value) == 1:
            raw_dot = int(d.gemv_dot_flat.value) & 0x1FFFF
            signed_dot = raw_dot - 0x20000 if (raw_dot & 0x10000) else raw_dot
            self.observed_dots.append((signed_dot, int(d.gemv_e_out_flat.value) & 0xFF))

    async def reset(self) -> None:
        d = self.dut
        d.rst_n.value = 0
        d.start.value = 0
        d.num_layers.value = 0
        d.token_pos_in.value = 0
        d.weight_out_ready.value = 1
        d.gemv_xq_blk.value = 0
        d.gemv_e_flat.value = 0
        d.rmsnorm_in_valid.value = 0
        d.rmsnorm_op.value = 0
        d.rmsnorm_x_in.value = 0
        d.rmsnorm_w_in.value = 0
        d.rmsnorm_stage_done.value = 0
        d.rope_in_valid.value = 0
        d.rope_x0.value = 0
        d.rope_x1.value = 0
        d.rope_phi.value = 0
        d.rope_stage_done.value = 0
        d.kv_clear_all.value = 0
        d.kv_layer_clear_valid.value = 0
        d.kv_layer_clear_id.value = 0
        d.kv_sliding_en.value = 0
        d.kv_iter_start.value = 0
        d.kv_iter_next.value = 0
        d.softmax_start.value = 0
        d.softmax_use_sink.value = 0
        d.softmax_score_valid.value = 0
        d.softmax_finalize.value = 0
        d.softmax_score_in.value = 0
        d.attn_stage_done.value = 0
        d.router_clear.value = 0
        d.router_in_valid.value = 0
        d.router_in_logit.value = 0
        d.router_in_id.value = 0
        d.router_stage_done.value = 0
        d.swiglu_in_valid.value = 0
        d.swiglu_gate.value = 0
        d.swiglu_up.value = 0
        d.res_in_valid.value = 0
        d.res_in_last.value = 0
        d.res_a.value = 0
        d.res_b.value = 0
        d.res_out_ready.value = 1
        d.sdram_dq_in.value = 0

        for _ in range(4):
            await self.step_sdram()
        d.rst_n.value = 1
        await RisingEdge(d.clk)


async def _run_soc_token_pass(
    dut,
    *,
    num_layers: int,
    token_pos_in: int,
    max_cycles: int,
) -> None:
    """Run and verify a full multi-layer token pass through gpt_oss_soc."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    h = SocHarness(dut)
    await h.reset()

    addr_map = SocAddrMap()
    model = GptOssSocModel(addr_map)
    expected_seq = model.expected_stage_sequence(num_layers)

    # Preload deterministic weights into SDRAM for all layers and ops
    for layer in range(num_layers):
        for op, count in [(0, addr_map.qkv_num_words), (1, addr_map.o_proj_num_words)]:
            desc = model.gemv_descriptor(op, layer, 0)
            for i in range(count):
                word = 0x10000000 | (layer << 20) | (op << 16) | i
                h.write_backing_word(desc.base_addr + i * desc.stride, word)
        for slot in range(4):
            desc = model.gemv_descriptor(2, layer, slot)
            for i in range(addr_map.expert_num_words):
                word = 0x20000000 | (layer << 20) | (slot << 16) | i
                h.write_backing_word(desc.base_addr + i * desc.stride, word)

    dut.num_layers.value = num_layers
    dut.token_pos_in.value = token_pos_in

    # Drive deterministic INT8 activation block and E8M0 scale for mxdot_wide_array
    xq = [((i * 7 + 3) % 21) - 10 for i in range(32)]
    xq_packed = int.from_bytes(bytes((v & 0xFF) for v in xq), "little")
    e_in = 0x7F
    dut.gemv_xq_blk.value = xq_packed
    dut.gemv_e_flat.value = e_in

    dut.start.value = 1
    await h.step_sdram()
    await RisingEdge(dut.clk)
    dut.start.value = 0

    observed_seq: list[tuple[str, int, int]] = []
    gemv_streams: dict[tuple[str, int, int], list[tuple[int, bool]]] = {}

    a_bits = fp32_to_bits(1.25)
    b_bits = fp32_to_bits(2.5)
    expected_res_bits = fp32_add_bits(a_bits, b_bits)

    for _ in range(max_cycles):
        await h.step_sdram()

        state = int(dut.state_out.value)
        state_name = STATE_NAMES.get(state, f"UNK_{state}")
        layer = int(dut.layer_idx.value)
        slot = int(dut.expert_slot.value)

        # Capture weight stream beats before RisingEdge
        if int(dut.weight_out_valid.value) and int(dut.weight_out_ready.value):
            key = (state_name, layer, slot)
            gemv_streams.setdefault(key, []).append(
                (int(dut.weight_out_data.value), bool(int(dut.weight_out_last.value)))
            )

        await RisingEdge(dut.clk)

        if state == 14:  # S_DONE
            break

        if int(dut.rmsnorm_req_valid.value):
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
            dut.rmsnorm_stage_done.value = 1
            await h.step_sdram()
            await RisingEdge(dut.clk)
            dut.rmsnorm_stage_done.value = 0
        elif state in (3, 7, 11):  # S_QKV_PROJ, S_O_PROJ, S_EXPERT_LOOP (handled by DMA)
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
        elif int(dut.rope_req_valid.value):
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
            dut.rope_stage_done.value = 1
            await h.step_sdram()
            await RisingEdge(dut.clk)
            dut.rope_stage_done.value = 0
        elif state == 5:  # S_KV_UPDATE
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
        elif int(dut.attn_req_valid.value):
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
            dut.attn_stage_done.value = 1
            await h.step_sdram()
            await RisingEdge(dut.clk)
            dut.attn_stage_done.value = 0
        elif int(dut.router_req_valid.value):
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
            dut.router_stage_done.value = 1
            await h.step_sdram()
            await RisingEdge(dut.clk)
            dut.router_stage_done.value = 0
        elif int(dut.res_req_valid.value):
            if not observed_seq or observed_seq[-1] != (state_name, layer, slot):
                observed_seq.append((state_name, layer, slot))
            dut.res_in_valid.value = 1
            dut.res_in_last.value = 1
            dut.res_a.value = a_bits
            dut.res_b.value = b_bits
            await h.step_sdram()
            await RisingEdge(dut.clk)
            dut.res_in_valid.value = 0
            dut.res_in_last.value = 0
            await h.step_sdram()
            await RisingEdge(dut.clk)
            assert int(dut.res_out_valid.value) == 1
            assert int(dut.res_y.value) == expected_res_bits

    assert int(dut.done.value) == 1, "DUT did not reach S_DONE"
    assert int(dut.busy.value) == 0, "DUT still busy in S_DONE"
    assert int(dut.token_pos.value) == token_pos_in
    assert h.chip.invalid == 0, f"SDRAM protocol violations: {h.chip.invalid}"
    assert observed_seq == expected_seq, (
        f"Stage sequence mismatch:\n  observed={observed_seq}\n  expected={expected_seq}"
    )

    expected_dots: list[tuple[int, int]] = []
    for layer in range(num_layers):
        for state_name, op, slot in [
            ("S_QKV_PROJ", 0, 0),
            ("S_O_PROJ", 1, 0),
            ("S_EXPERT_LOOP", 2, 0),
            ("S_EXPERT_LOOP", 2, 1),
            ("S_EXPERT_LOOP", 2, 2),
            ("S_EXPERT_LOOP", 2, 3),
        ]:
            key = (state_name, layer, slot)
            exp_stream = model.expected_gemv_stream(h.read_backing_word, op, layer, slot)
            assert gemv_streams.get(key) == exp_stream, (
                f"Weight stream mismatch for {key}:\n"
                f"  got={gemv_streams.get(key)}\n"
                f"  exp={exp_stream}"
            )
            expected_dots.extend(
                model.expected_gemv_dots(h.read_backing_word, op, layer, slot, xq, e_in)
            )

    assert h.observed_dots == expected_dots, (
        f"mxdot_wide_array dot mismatch:\n  got={h.observed_dots}\n  exp={expected_dots}"
    )


@cocotb.test()
async def test_soc_2layer_token_pass(dut) -> None:
    """Verify a 2-layer token pass through gpt_oss_soc with SDRAM weight streaming."""
    await _run_soc_token_pass(dut, num_layers=2, token_pos_in=7, max_cycles=6000)


@cocotb.test()
async def test_soc_24layer_gpt_oss_token_pass(dut) -> None:
    """Verify a full 24-layer gpt-oss-20b token pass through gpt_oss_soc."""
    await _run_soc_token_pass(dut, num_layers=24, token_pos_in=15, max_cycles=80000)


def test_gpt_oss_soc() -> None:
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
        REPO_ROOT / "rtl/mem/weight_dma.sv",
        REPO_ROOT / "rtl/mem/sdram_ctrl.sv",
        REPO_ROOT / "neon_mxdot/rtl/mxdot_lane.sv",
        REPO_ROOT / "neon_mxdot/rtl/mxdot_dotpath.sv",
        REPO_ROOT / "neon_mxdot/rtl/mxdot_wide_row.sv",
        REPO_ROOT / "neon_mxdot/rtl/mxdot_wide_array.sv",
        REPO_ROOT / "rtl/top/gpt_oss_soc.sv",
    ]

    build_args = ["-Wall", "-Wno-TIMESCALEMOD", "-Wno-SYNCASYNCNET"] if sim == "verilator" else []

    runner.build(
        sources=sources,
        hdl_toplevel="gpt_oss_soc",
        build_dir=str(REPO_ROOT / "build" / "gpt_oss_soc"),
        build_args=build_args,
        always=True,
    )
    runner.test(
        hdl_toplevel="gpt_oss_soc",
        test_module="tb.test_gpt_oss_soc",
    )
