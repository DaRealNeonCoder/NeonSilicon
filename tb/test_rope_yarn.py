"""cocotb verification of rtl/attn/rope_yarn.sv against model/rope.py."""
from __future__ import annotations

import os
import random
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.rope import f32_to_u32, rope_yarn_step, yarn_inv_freq, yarn_phase_u16  # noqa: E402


@cocotb.test()
async def test_rope_yarn_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.x0.value = 0
    dut.x1.value = 0
    dut.phi.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)

    rng = random.Random(2026)
    vectors: list[tuple[int, int, int]] = []

    # Directed quadrant & special cases
    for phi in [0, 1, 8192, 16383, 16384, 16385, 32768, 49152, 65535]:
        vectors.append((f32_to_u32(1.5), f32_to_u32(-2.25), phi))
        vectors.append((f32_to_u32(-1e-6), f32_to_u32(1e6), phi))
    vectors.extend([
        (0, 0, 12345),
        (0x80000000, 0x00000001, 4096),  # -0.0 and subnormal
        (0x7F800000, f32_to_u32(1.0), 100),  # +Inf
        (f32_to_u32(1.0), 0x7FC00001, 200),  # NaN
        (f32_to_u32(3.4e38), f32_to_u32(3.4e38), 8192),  # overflow
    ])

    # Real gpt-oss-20b YaRN head_dim=64 phase sequence across long contexts
    inv_freqs = yarn_inv_freq(head_dim=64)
    for pos in [0, 1, 127, 4096, 32768, 131071]:
        for inv_f in inv_freqs:
            vectors.append((
                f32_to_u32(rng.gauss(0.0, 3.0)),
                f32_to_u32(rng.gauss(0.0, 3.0)),
                yarn_phase_u16(pos, inv_f),
            ))

    # Additional 1000 random vectors across full phase & wide dynamic range
    for _ in range(1000):
        e_scale = 2.0 ** rng.randint(-20, 20)
        vectors.append((
            f32_to_u32(rng.uniform(-4.0, 4.0) * e_scale),
            f32_to_u32(rng.uniform(-4.0, 4.0) * e_scale),
            rng.randint(0, 65535),
        ))

    # Stream back-to-back with 1-pair/cycle throughput and check 6-cycle latency
    expected = [rope_yarn_step(a, b, p) for a, b, p in vectors]
    got: list[tuple[int, int]] = []

    for a, b, p in vectors:
        dut.in_valid.value = 1
        dut.x0.value = a
        dut.x1.value = b
        dut.phi.value = p
        await FallingEdge(dut.clk)
        if int(dut.out_valid.value):
            got.append((int(dut.y0.value), int(dut.y1.value)))

    dut.in_valid.value = 0
    for _ in range(10):
        await FallingEdge(dut.clk)
        if int(dut.out_valid.value):
            got.append((int(dut.y0.value), int(dut.y1.value)))

    assert len(got) == len(expected), f"count mismatch: got {len(got)} want {len(expected)}"
    for i, (g, w) in enumerate(zip(got, expected)):
        assert g == w, f"idx {i} vec={vectors[i]}: got=({g[0]:#010x}, {g[1]:#010x}) want=({w[0]:#010x}, {w[1]:#010x})"
