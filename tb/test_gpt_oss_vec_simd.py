"""Cocotb + pytest bit-exact verification for rtl/top/gpt_oss_vec_simd.sv (LANES=16)."""

from __future__ import annotations

import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from cocotb_tools.runner import get_runner

from model.rmsnorm import f32_to_u32, fp32_mul_ftz, rsqrt_lut_nr_step
from model.rope import rope_yarn_step
from model.swiglu import swiglu_pwl64_step
from model.vec_add_fp32 import fp32_add_u32

REPO_ROOT = Path(__file__).resolve().parent.parent
LANES = 16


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


@cocotb.test()
async def test_simd_16lane_all_ops(dut):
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

    n_norm_vecs = 2880 // LANES  # 180 vectors = full gpt-oss-20b d_model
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
    assert norm_got == norm_exp, "RMSNorm 16-lane mismatch"
    assert cycles <= n_norm_vecs + 8

    # 2. SwiGLU PWL64: 32 vectors = 512 elements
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
    assert sw_got == sw_exp, "SwiGLU 16-lane mismatch"

    # 3. RoPE YaRN: 32 vectors = 512 complex pairs = 1024 elements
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
    assert rp_got == rp_exp, "RoPE 16-lane mismatch"

    # 4. 2-Stage Pipelined Residual VecAdd: 32 vectors = 512 elements w/ 30% backpressure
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
    assert va_got == va_exp, "VecAdd 16-lane pipe2 mismatch"


def test_gpt_oss_vec_simd():
    sim = os.getenv("SIM", "verilator")
    runner = get_runner(sim)
    runner.build(
        sources=[
            REPO_ROOT / "rtl" / "norm" / "rmsnorm_lut.sv",
            REPO_ROOT / "rtl" / "norm" / "rmsnorm_scale_pipe.sv",
            REPO_ROOT / "rtl" / "act" / "swiglu_pwl64.sv",
            REPO_ROOT / "rtl" / "attn" / "rope_yarn.sv",
            REPO_ROOT / "rtl" / "norm" / "vec_add_fp32.sv",
            REPO_ROOT / "rtl" / "top" / "gpt_oss_vec_simd.sv",
        ],
        hdl_toplevel="gpt_oss_vec_simd",
        parameters={"LANES": LANES},
        build_dir=str(REPO_ROOT / "tb" / "build" / "gpt_oss_vec_simd"),
        always=True,
    )
    runner.test(
        hdl_toplevel="gpt_oss_vec_simd",
        test_module="tb.test_gpt_oss_vec_simd",
    )
