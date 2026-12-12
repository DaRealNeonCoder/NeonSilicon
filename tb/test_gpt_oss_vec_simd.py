"""Bit-exact vector cluster tests, including NeonBolt's SRAM tile schedule."""

from __future__ import annotations

import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb_tools.runner import get_runner
import pytest

from model.rmsnorm import f32_to_u32, fp32_mul_ftz, rsqrt_lut_nr_step
from model.rope import rope_yarn_step
from model.swiglu import swiglu_pwl64_step
from model.vec_add_fp32 import fp32_add_u32

REPO_ROOT = Path(__file__).resolve().parent.parent
LANES = int(os.getenv("TEST_VEC_LANES", "16"))


def pack_u32_vec(vals: list[int]) -> int:
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFFFFFFFF) << (32 * i)
    return out


def unpack_u32_vec(packed: int, n: int = LANES) -> list[int]:
    return [(packed >> (32 * i)) & 0xFFFFFFFF for i in range(n)]


def pack_u16_vec(vals: list[int]) -> int:
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFFFF) << (16 * i)
    return out


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.rsqrt_in_valid.value = 0
    dut.rsqrt_mean_sq.value = 0
    dut.norm_scale_valid.value = 0
    dut.norm_x_flat.value = 0
    dut.norm_w_flat.value = 0
    if hasattr(dut, "tile_valid"):
        dut.tile_valid.value = 0
    else:
        dut.swiglu_in_valid.value = 0
    dut.swiglu_gate_flat.value = 0
    dut.swiglu_up_flat.value = 0
    dut.rope_in_valid.value = 0
    dut.rope_x0_flat.value = 0
    dut.rope_x1_flat.value = 0
    dut.rope_phi_flat.value = 0
    dut.res_in_valid.value = 0
    dut.res_in_last.value = 0
    dut.res_a_flat.value = 0
    dut.res_b_flat.value = 0
    dut.res_out_ready.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def check_stream(dut, rng):
    words = 2880 // LANES
    # First expert at N5 SRAM bandwidth, then consecutive commits under
    # backpressure. Model one synchronous read cycle from the accumulator.
    for commits in [(98, 188, 278, 368), (0, 1, 2, 3)]:
        inputs = [
            ([f32_to_u32(rng.uniform(-9, 9)) for _ in range(LANES)],
             [f32_to_u32(rng.uniform(-9, 9)) for _ in range(LANES)])
            for _ in range(words)
        ]
        tile = reads = writes = 0
        pending = None
        for cycle in range(600):
            valid = tile < 4 and cycle >= commits[tile]
            dut.tile_valid.value = int(valid)
            if pending is not None:
                gate, up = inputs[pending]
                dut.swiglu_gate_flat.value = pack_u32_vec(gate)
                dut.swiglu_up_flat.value = pack_u32_vec(up)
            await Timer(1, unit="ns")
            if valid and int(dut.tile_ready.value):
                tile += 1
            pending = None
            if int(dut.pair_rd_en.value):
                assert reads < (0, 768, 1472, 2176, 2880)[tile] // LANES
                assert int(dut.pair_rd_addr.value) == reads
                pending = reads
                reads += 1
            assert int(dut.expert_act_last.value) == (
                int(dut.swiglu_out_valid.value) and writes == words - 1
            )
            if int(dut.swiglu_out_valid.value):
                assert int(dut.act_wr_addr.value) == writes
                expected = [swiglu_pwl64_step(g, u) for g, u in zip(*inputs[writes])]
                assert unpack_u32_vec(int(dut.swiglu_out_flat.value)) == expected
                writes += 1
            await RisingEdge(dut.clk)
            if writes == words:
                break
        assert reads == writes == words
        if commits[0]:
            assert cycle + 1 == 368 + 704 // LANES + 7
        else:
            assert cycle + 1 == words + 7


@cocotb.test()
async def test_simd_all_ops(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    rng = random.Random(2026)

    # 1. RMSNorm: 1x OP_RSQRT + full 2880-d vector (180 cycles @ 16 lanes)
    mean_sq_u32 = f32_to_u32(1.73205)
    exp_inv_rms = rsqrt_lut_nr_step(mean_sq_u32)

    dut.rsqrt_in_valid.value = 1
    dut.rsqrt_mean_sq.value = mean_sq_u32
    await RisingEdge(dut.clk)
    dut.rsqrt_in_valid.value = 0

    for _ in range(30):
        await RisingEdge(dut.clk)
        if int(dut.rsqrt_out_valid.value) == 1:
            break
    assert int(dut.rsqrt_inv_rms.value) == exp_inv_rms

    n_norm_vecs = 2880 // LANES
    norm_in = [
        ([f32_to_u32(rng.uniform(-8.0, 8.0)) for _ in range(LANES)],
         [f32_to_u32(rng.uniform(-2.0, 2.0)) for _ in range(LANES)])
        for _ in range(n_norm_vecs)
    ]
    norm_exp = [
        [fp32_mul_ftz(fp32_mul_ftz(x, w), exp_inv_rms) for x, w in zip(xs, ws)]
        for xs, ws in norm_in
    ]
    norm_got: list[list[int]] = []
    cycles = 0
    for i in range(n_norm_vecs + 8):
        if i < n_norm_vecs:
            dut.norm_scale_valid.value = 1
            dut.norm_x_flat.value = pack_u32_vec(norm_in[i][0])
            dut.norm_w_flat.value = pack_u32_vec(norm_in[i][1])
        else:
            dut.norm_scale_valid.value = 0
        await RisingEdge(dut.clk)
        cycles += 1
        if int(dut.norm_out_valid.value) == 1:
            norm_got.append(unpack_u32_vec(int(dut.norm_y_flat.value)))
    assert norm_got == norm_exp, "RMSNorm mismatch"
    assert cycles <= n_norm_vecs + 8

    if hasattr(dut, "tile_valid"):
        await check_stream(dut, rng)
    else:
        await check_swiglu(dut, rng)
    await check_rope_and_add(dut, rng)


async def check_swiglu(dut, rng):
    sw_in = [
        ([f32_to_u32(rng.uniform(-9.0, 9.0)) for _ in range(LANES)],
         [f32_to_u32(rng.uniform(-9.0, 9.0)) for _ in range(LANES)])
        for _ in range(32)
    ]
    sw_exp = [[swiglu_pwl64_step(g, u) for g, u in zip(gs, us)] for gs, us in sw_in]
    sw_got: list[list[int]] = []
    for i in range(len(sw_in) + 12):
        if i < len(sw_in):
            dut.swiglu_in_valid.value = 1
            dut.swiglu_gate_flat.value = pack_u32_vec(sw_in[i][0])
            dut.swiglu_up_flat.value = pack_u32_vec(sw_in[i][1])
        else:
            dut.swiglu_in_valid.value = 0
        await RisingEdge(dut.clk)
        if int(dut.swiglu_out_valid.value) == 1:
            sw_got.append(unpack_u32_vec(int(dut.swiglu_out_flat.value)))
    assert sw_got == sw_exp, "SwiGLU mismatch"

async def check_rope_and_add(dut, rng):
    rp_in = [
        ([f32_to_u32(rng.uniform(-5.0, 5.0)) for _ in range(LANES)],
         [f32_to_u32(rng.uniform(-5.0, 5.0)) for _ in range(LANES)],
         [rng.randint(0, 65535) for _ in range(LANES)])
        for _ in range(32)
    ]
    rp_exp = [
        tuple(zip(*(rope_yarn_step(x0, x1, phi) for x0, x1, phi in zip(x0s, x1s, phis))))
        for x0s, x1s, phis in rp_in
    ]
    rp_got = []
    for i in range(len(rp_in) + 12):
        if i < len(rp_in):
            dut.rope_in_valid.value = 1
            dut.rope_x0_flat.value = pack_u32_vec(rp_in[i][0])
            dut.rope_x1_flat.value = pack_u32_vec(rp_in[i][1])
            dut.rope_phi_flat.value = pack_u16_vec(rp_in[i][2])
        else:
            dut.rope_in_valid.value = 0
        await RisingEdge(dut.clk)
        if int(dut.rope_out_valid.value) == 1:
            rp_got.append(
                (tuple(unpack_u32_vec(int(dut.rope_y0_flat.value))),
                 tuple(unpack_u32_vec(int(dut.rope_y1_flat.value))))
            )
    assert rp_got == rp_exp, "RoPE mismatch"

    # 2-stage residual VecAdd with 30% backpressure
    va_in = [
        ([rng.getrandbits(32) for _ in range(LANES)],
         [rng.getrandbits(32) for _ in range(LANES)],
         1 if i == 31 else 0)
        for i in range(32)
    ]
    va_exp = [([fp32_add_u32(a, b) for a, b in zip(aa, bb)], last) for aa, bb, last in va_in]
    va_got = []
    idx = 0
    while len(va_got) < len(va_in):
        dut.res_out_ready.value = 0 if rng.random() < 0.30 else 1
        if idx < len(va_in):
            dut.res_in_valid.value = 1
            dut.res_a_flat.value = pack_u32_vec(va_in[idx][0])
            dut.res_b_flat.value = pack_u32_vec(va_in[idx][1])
            dut.res_in_last.value = va_in[idx][2]
        else:
            dut.res_in_valid.value = 0
            dut.res_in_last.value = 0
        await RisingEdge(dut.clk)
        if idx < len(va_in) and int(dut.res_in_valid.value) and int(dut.res_in_ready.value):
            idx += 1
        if int(dut.res_out_valid.value) and int(dut.res_out_ready.value):
            va_got.append((unpack_u32_vec(int(dut.res_y_flat.value)), int(dut.res_out_last.value)))
    assert va_got == va_exp, "VecAdd pipe2 mismatch"


@pytest.mark.parametrize("top,lanes", [
    ("gpt_oss_vec_simd", 16), ("neonbolt_sram_vec", 16), ("neonbolt_sram_vec", 64),
])
def test_gpt_oss_vec_simd(top, lanes):
    sim = os.getenv("SIM", "verilator")
    runner = get_runner(sim)
    build = REPO_ROOT / "tb" / "build" / f"{top}_{lanes}"
    runner.build(
        sources=[
            REPO_ROOT / "rtl" / "norm" / "rmsnorm_lut.sv",
            REPO_ROOT / "rtl" / "norm" / "rmsnorm_scale_pipe.sv",
            REPO_ROOT / "rtl" / "act" / "swiglu_pwl64.sv",
            REPO_ROOT / "rtl" / "attn" / "rope_yarn.sv",
            REPO_ROOT / "rtl" / "norm" / "vec_add_fp32.sv",
            REPO_ROOT / "rtl" / "top" / "gpt_oss_vec_simd.sv",
            REPO_ROOT / "rtl" / "top" / "neonbolt_sram_vec.sv",
        ],
        hdl_toplevel=top,
        parameters={"LANES": lanes},
        build_dir=build,
        timescale=("1ns", "1ps"),
        always=True,
    )
    runner.test(
        hdl_toplevel=top,
        extra_env={"TEST_VEC_LANES": str(lanes)},
        test_module="tb.test_gpt_oss_vec_simd",
    )
