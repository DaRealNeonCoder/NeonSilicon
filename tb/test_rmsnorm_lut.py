"""cocotb verification of rtl/norm/rmsnorm_lut.sv against model/rmsnorm.py."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.rmsnorm import RmsNormModel, f32_to_u32, u32_to_f32
from tb.grid_sim import run_sim


async def _reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.op.value = 0
    dut.x_in.value = 0
    dut.w_in.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def _do_op(dut, op: int, x_u32: int, w_u32: int = 0) -> int:
    while not int(dut.in_ready.value):
        await RisingEdge(dut.clk)
    dut.in_valid.value = 1
    dut.op.value = op
    dut.x_in.value = x_u32
    dut.w_in.value = w_u32
    await RisingEdge(dut.clk)
    dut.in_valid.value = 0
    for _ in range(20):
        if int(dut.out_valid.value):
            return int(dut.out.value)
        await RisingEdge(dut.clk)
    raise AssertionError("Timed out waiting for out_valid")


@cocotb.test()
async def test_rmsnorm_rsqrt_corners_and_random(dut):
    await _reset(dut)
    mdl = RmsNormModel()

    corners = [
        f32_to_u32(1.0),
        f32_to_u32(4.0),
        f32_to_u32(0.25),
        f32_to_u32(2.0),
        f32_to_u32(0.5),
        f32_to_u32(1e-5),       # rms_norm_eps boundary
        f32_to_u32(1e-30),      # tiny positive normal
        f32_to_u32(1e30),       # huge positive normal
        0x00000000,             # +0 -> +Inf
        0x80000000,             # -0 -> +Inf
        0x00000001,             # subnormal -> +Inf
        0x7F800000,             # +Inf -> +0
        0xFF800000,             # -Inf -> QNaN
        0xBF800000,             # -1.0 -> QNaN
        0x7FC00001,             # NaN -> QNaN
    ]
    for i, x_u in enumerate(corners):
        got = await _do_op(dut, 0, x_u)
        want = mdl.op_rsqrt(x_u)
        assert got == want, f"Corner {i} (x=0x{x_u:08x}): got=0x{got:08x} want=0x{want:08x}"
        assert int(dut.inv_rms_out.value) == want

    # 300 random positive values across 1e-35 .. 1e+35
    rng = np.random.default_rng(101)
    xs = (10.0 ** rng.uniform(-35.0, 35.0, 300)).astype(np.float32)
    max_ulp = 0
    for i, xv in enumerate(xs):
        x_u = f32_to_u32(float(xv))
        got = await _do_op(dut, 0, x_u)
        want = mdl.op_rsqrt(x_u)
        assert got == want, f"Random rsqrt {i} bit mismatch: got=0x{got:08x} want=0x{want:08x}"
        ref_u = f32_to_u32(float(1.0 / math.sqrt(float(xv))))
        max_ulp = max(max_ulp, abs(got - ref_u))
    dut._log.info(f"rmsnorm_lut OP_RSQRT 300 random: 0 bit mismatches, max_ulp={max_ulp} vs exact FP32")
    assert max_ulp <= 2


@cocotb.test()
async def test_rmsnorm_full_vector_gptoss_scale(dut):
    """End-to-end RMSNorm of a 128-dim activation vector with realistic outliers."""
    await _reset(dut)
    mdl = RmsNormModel()
    rng = np.random.default_rng(2026)

    x = rng.normal(0.0, 0.7, 128).astype(np.float32)
    x[[3, 47, 112]] *= 20.0
    w = rng.normal(1.0, 0.25, 128).astype(np.float32)
    eps = np.float32(1e-5)

    var_eps = float(np.mean(x * x, dtype=np.float32) + eps)
    inv_got = await _do_op(dut, 0, f32_to_u32(var_eps))
    inv_want = mdl.op_rsqrt(f32_to_u32(var_eps))
    assert inv_got == inv_want

    out_got = np.zeros(128, dtype=np.float32)
    for i in range(128):
        xu = f32_to_u32(float(x[i]))
        wu = f32_to_u32(float(w[i]))
        got_u = await _do_op(dut, 1, xu, wu)
        want_u = mdl.op_scale(xu, wu)
        assert got_u == want_u, f"Scale idx {i} mismatch: got=0x{got_u:08x} want=0x{want_u:08x}"
        out_got[i] = u32_to_f32(got_u)

    ref = (x / np.sqrt(var_eps) * w).astype(np.float32)
    rel_rmse = float(np.sqrt(np.mean((out_got - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    cos = float(np.dot(out_got, ref) / (np.linalg.norm(out_got) * np.linalg.norm(ref)))
    dut._log.info(f"rmsnorm_lut full 128-d vector: 0 bit mismatches | rel_rmse={rel_rmse:.3e} cos_sim={cos:.8f}")
    assert rel_rmse < 1e-6
    assert cos > 0.9999999


def test_rmsnorm_lut_sim(tmp_path):
    netlist = os.getenv("RMSNORM_LUT_NETLIST")
    if netlist:
        models = Path(os.environ["SKY130_MODELS"])
        sources = [models / "primitives.v", models / "sky130_fd_sc_hd.v", Path(netlist)]
        sim = "icarus"
    else:
        sources = [Path(ROOT) / "rtl/norm/rmsnorm_lut.sv"]
        sim = os.getenv("SIM", "verilator")
    run_sim(tmp_path, "tb.test_rmsnorm_lut", "rmsnorm_lut", sources, sim=sim,
            timescale=("1ns", "1ps"), always=True)
