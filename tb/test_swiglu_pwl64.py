"""cocotb verification of rtl/act/swiglu_pwl64.sv against model/swiglu.py."""
from __future__ import annotations

import os
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.swiglu import f32_to_u32, swiglu_fp32_ref, swiglu_pwl64_step, u32_to_f32

LATENCY = 6


async def _reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.gate.value = 0
    dut.up.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def _run_stream(dut, pairs: list[tuple[int, int]]) -> list[int]:
    """Stream (gate_u32, up_u32) back-to-back and collect outputs."""
    got: list[int] = []
    total = len(pairs) + LATENCY + 2
    for cyc in range(total):
        if cyc < len(pairs):
            dut.in_valid.value = 1
            dut.gate.value = pairs[cyc][0]
            dut.up.value = pairs[cyc][1]
        else:
            dut.in_valid.value = 0
            dut.gate.value = 0
            dut.up.value = 0
        await RisingEdge(dut.clk)
        if int(dut.out_valid.value):
            got.append(int(dut.out.value))
    assert len(got) == len(pairs), f"Expected {len(pairs)} outputs, got {len(got)}"
    return got


@cocotb.test()
async def test_swiglu_directed_corners(dut):
    await _reset(dut)
    specials = [
        (0.0, 0.0),
        (-0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (7.0, 7.0),       # max positive clamp -> ~56.0
        (100.0, 100.0),   # far above clamp -> same as (7.0, 7.0)
        (7.0, -7.0),      # up + 1 = -6.0 -> ~-42.0
        (7.0, -1.0),      # up + 1 = 0 -> exact +0.0
        (-5.8, 3.0),      # near negative cutoff
        (-6.0, 3.0),      # at negative cutoff -> exact +0.0
        (-100.0, 7.0),    # deep negative -> exact +0.0
        (1e-4, 2.0),      # tiny positive gate
        (-1e-4, -2.0),    # tiny negative gate
        (1e-20, 5.0),     # sub-Q14 gate -> exact +0.0
        (0.15625, 0.5),   # exact segment knot
        (3.5, -3.5),
        (-2.25, 4.75),
    ]
    pairs = [(f32_to_u32(g), f32_to_u32(u)) for g, u in specials]
    # Add IEEE raw specials: +Inf, -Inf, QNaN, subnormal
    pairs += [
        (0x7F800000, 0x3F800000),  # +Inf, 1.0 -> clamped to gate=7, up=1
        (0xFF800000, 0x3F800000),  # -Inf, 1.0 -> exact 0
        (0x3F800000, 0x7F800000),  # 1.0, +Inf -> clamped up=7
        (0x3F800000, 0xFF800000),  # 1.0, -Inf -> clamped up=-7
        (0x7FC00001, 0x3F800000),  # NaN gate -> QNaN
        (0x3F800000, 0x7FC00001),  # NaN up -> QNaN
        (0x00000001, 0x3F800000),  # subnormal gate -> 0
    ]
    got = await _run_stream(dut, pairs)
    for i, ((g_u, u_u), out_u) in enumerate(zip(pairs, got)):
        want_u = swiglu_pwl64_step(g_u, u_u)
        assert out_u == want_u, (
            f"Corner {i} mismatch: gate=0x{g_u:08x} up=0x{u_u:08x} "
            f"got=0x{out_u:08x} want=0x{want_u:08x}"
        )


@cocotb.test()
async def test_swiglu_random_2000(dut):
    await _reset(dut)
    rng = np.random.default_rng(2026)
    g = rng.normal(0.0, 3.0, 2000).astype(np.float32)
    u = rng.normal(0.0, 3.0, 2000).astype(np.float32)
    pairs = [(f32_to_u32(float(a)), f32_to_u32(float(b))) for a, b in zip(g, u)]
    got = await _run_stream(dut, pairs)

    got_f = []
    ref_f = []
    for i, ((g_u, u_u), out_u) in enumerate(zip(pairs, got)):
        want_u = swiglu_pwl64_step(g_u, u_u)
        assert out_u == want_u, f"Random {i} bit mismatch: got=0x{out_u:08x} want=0x{want_u:08x}"
        got_f.append(u32_to_f32(out_u))
        ref_f.append(swiglu_fp32_ref(float(g[i]), float(u[i])))

    got_arr = np.array(got_f)
    ref_arr = np.array(ref_f)
    rel_rmse = float(np.sqrt(np.mean((got_arr - ref_arr) ** 2)) / np.sqrt(np.mean(ref_arr ** 2)))
    cos = float(np.dot(got_arr, ref_arr) / (np.linalg.norm(got_arr) * np.linalg.norm(ref_arr)))
    dut._log.info(f"swiglu_pwl64 2000 random: 0 bit mismatches | rel_rmse={rel_rmse:.3e} cos_sim={cos:.8f}")
    assert rel_rmse < 2e-4
    assert cos > 0.999999
