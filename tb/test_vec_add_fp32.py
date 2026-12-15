"""Cocotb + pytest testbench for rtl/norm/vec_add_fp32.sv."""

import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from tb.grid_sim import run_sim

from model.vec_add_fp32 import (
    NINF_U32,
    NZERO_U32,
    PINF_U32,
    PZERO_U32,
    QNAN_U32,
    f32_to_u32,
    fp32_add_u32,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMESCALE = ("1ns", "1ps")


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.in_last.value = 0
    dut.a.value = 0
    dut.b.value = 0
    dut.out_ready.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_stream(dut, vectors, backpressure_prob=0.0, seed=42):
    rng = random.Random(seed)
    expected = [(fp32_add_u32(a, b), last) for a, b, last in vectors]
    got = []

    idx = 0
    n = len(vectors)

    while len(got) < n:
        # Drive out_ready
        if backpressure_prob > 0.0:
            dut.out_ready.value = 0 if rng.random() < backpressure_prob else 1
        else:
            dut.out_ready.value = 1

        # Drive input
        if idx < n:
            dut.in_valid.value = 1
            dut.a.value = vectors[idx][0]
            dut.b.value = vectors[idx][1]
            dut.in_last.value = vectors[idx][2]
        else:
            dut.in_valid.value = 0
            dut.in_last.value = 0

        await RisingEdge(dut.clk)

        # Check accepted input
        if idx < n and int(dut.in_valid.value) == 1 and int(dut.in_ready.value) == 1:
            idx += 1

        # Check accepted output
        if int(dut.out_valid.value) == 1 and int(dut.out_ready.value) == 1:
            got.append((int(dut.y.value), int(dut.out_last.value)))

    dut.in_valid.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)

    assert len(got) == len(expected), f"count mismatch: {len(got)} vs {len(expected)}"
    for i, ((gy, gl), (ey, el)) in enumerate(zip(got, expected)):
        a, b, _ = vectors[i]
        assert gy == ey, (
            f"idx={i} a=0x{a:08x} b=0x{b:08x}: "
            f"got y=0x{gy:08x}, expected 0x{ey:08x}"
        )
        assert gl == el, f"idx={i} last mismatch: got {gl}, expected {el}"


@cocotb.test()
async def test_directed_corners(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    corners = [
        # Zeros
        (PZERO_U32, PZERO_U32, 0),
        (NZERO_U32, NZERO_U32, 0),
        (PZERO_U32, NZERO_U32, 0),
        (NZERO_U32, PZERO_U32, 1),
        # Infinities & NaNs
        (PINF_U32, PINF_U32, 0),
        (NINF_U32, NINF_U32, 0),
        (PINF_U32, NINF_U32, 0),
        (NINF_U32, PINF_U32, 0),
        (PINF_U32, f32_to_u32(1.0), 0),
        (NINF_U32, f32_to_u32(-1.0), 0),
        (QNAN_U32, f32_to_u32(1.0), 0),
        (f32_to_u32(1.0), 0x7F80_0001, 1),  # sNaN
        # Exact cancellation
        (f32_to_u32(1.5), f32_to_u32(-1.5), 0),
        (f32_to_u32(1e-20), f32_to_u32(-1e-20), 0),
        (0x0000_0001, 0x8000_0001, 1),  # min subnormal cancellation
        # Overflow to inf
        (0x7F7F_FFFF, 0x7F7F_FFFF, 0),  # FLT_MAX + FLT_MAX
        (0xFF7F_FFFF, 0xFF7F_FFFF, 1),  # -FLT_MAX + -FLT_MAX
        # Subnormals & subnormal->normal boundary
        (0x0000_0001, 0x0000_0001, 0),
        (0x007F_FFFF, 0x0000_0001, 0),  # max subnormal + min subnormal -> min normal
        (0x0080_0000, 0x8000_0001, 0),  # min normal - min subnormal -> max subnormal
        (0x0040_0000, 0x0040_0000, 1),
        # RNE tie-to-even cases
        (0x3F80_0000, 0x3380_0000, 0),  # 1.0 + 2^-24 (even lsb -> round down)
        (0x3F80_0001, 0x3380_0000, 1),  # 1.0+ulp + 2^-24 (odd lsb -> round up)
    ]
    await run_stream(dut, corners, backpressure_prob=0.0)


@cocotb.test()
async def test_random_1000_backpressure(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    rng = random.Random(2026)
    vectors = []
    for i in range(1000):
        # Mix normal, subnormal, and edge exponents
        r = rng.random()
        if r < 0.1:
            ea = rng.choice([0, 1, 127, 254, 255])
            eb = rng.choice([0, 1, 127, 254, 255])
            a = (rng.randint(0, 1) << 31) | (ea << 23) | rng.randint(0, 0x7F_FFFF)
            b = (rng.randint(0, 1) << 31) | (eb << 23) | rng.randint(0, 0x7F_FFFF)
        else:
            a = rng.getrandbits(32)
            b = rng.getrandbits(32)
        last = 1 if (i % 16 == 15 or i == 999) else 0
        vectors.append((a, b, last))

    await run_stream(dut, vectors, backpressure_prob=0.35, seed=99)


def test_vec_add_fp32(tmp_path):
    netlist = os.getenv("VEC_ADD_FP32_NETLIST")
    if netlist:
        models = Path(os.environ["SKY130_MODELS"])
        run_sim(
            tmp_path, "tb.test_vec_add_fp32", "vec_add_fp32", sim="icarus",
            sources=[models / "primitives.v", models / "sky130_fd_sc_hd.v", Path(netlist)],
            timescale=TIMESCALE, always=True,
        )
        return

    sim = os.getenv("SIM", "verilator")
    run_sim(
        tmp_path, "tb.test_vec_add_fp32", "vec_add_fp32", sim=sim,
        sources=[REPO_ROOT / "rtl" / "norm" / "vec_add_fp32.sv"],
        timescale=TIMESCALE, always=True,
    )


def test_vec_add_fp32_pipe2(tmp_path):
    sim = os.getenv("SIM", "verilator")
    run_sim(
        tmp_path, "tb.test_vec_add_fp32", "vec_add_fp32", sim=sim,
        sources=[REPO_ROOT / "rtl" / "norm" / "vec_add_fp32.sv"],
        parameters={"PIPE_STAGES": 2},
        timescale=TIMESCALE, always=True,
    )
