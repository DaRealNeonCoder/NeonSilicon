"""cocotb verification of rtl/moe/router_top4.sv against model/router.py."""
from __future__ import annotations

import os
import random
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from router import f32_to_bits, router_top4_ref  # noqa: E402


def launch_edge(clk):
    # The routed wrapper already applies the SDC input delay. Launch on the
    # reference edge so the delay is relative to that edge, not half a cycle later.
    return RisingEdge(clk) if os.environ.get("GLS_CLK_PERIOD_NS") else FallingEdge(clk)


async def run_one_token(dut, logits_bits: list[int]) -> tuple[list[int], list[int]]:
    dut.clear.value = 1
    dut.in_valid.value = 0
    await launch_edge(dut.clk)
    dut.clear.value = 0

    for idx, bits in enumerate(logits_bits):
        dut.in_valid.value = 1
        dut.in_logit.value = bits
        dut.in_id.value = idx
        await launch_edge(dut.clk)

    dut.in_valid.value = 0
    await launch_edge(dut.clk)
    assert int(dut.top_valid.value) == 0b1111
    raw_l = int(dut.top_logit_flat.value)
    raw_i = int(dut.top_id_flat.value)
    got_logits = [(raw_l >> (32 * i)) & 0xFFFFFFFF for i in range(4)]
    got_ids = [(raw_i >> (5 * i)) & 0x1F for i in range(4)]
    return got_logits, got_ids


@cocotb.test()
async def test_router_top4_gptoss_32_experts(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.clear.value = 0
    dut.in_valid.value = 0
    dut.in_logit.value = 0
    dut.in_id.value = 0
    for _ in range(3):
        await launch_edge(dut.clk)
    dut.rst_n.value = 1
    await launch_edge(dut.clk)

    rng = random.Random(2026)

    # Directed edge cases: ties, -0.0 vs +0.0, all negative, -Inf, +Inf, ascending/descending
    directed = [
        [f32_to_bits(0.0)] * 32,
        [0x80000000 if i % 2 else 0x00000000 for i in range(32)],  # -0.0 and +0.0 ties
        [f32_to_bits(-100.0 + i) for i in range(32)],              # strictly increasing
        [f32_to_bits(100.0 - i) for i in range(32)],               # strictly decreasing
        [f32_to_bits(-float("inf"))] * 28 + [f32_to_bits(-1.0), f32_to_bits(0.0), f32_to_bits(1.0), f32_to_bits(float("inf"))],
        [f32_to_bits(-5.0 + (i % 5)) for i in range(32)],          # many ties
    ]

    for vec in directed:
        want_l, want_i = router_top4_ref(vec, width=32)
        got_l, got_i = await run_one_token(dut, vec)
        assert (got_l, got_i) == (want_l, want_i), f"directed mismatch: got {(got_l, got_i)} want {(want_l, want_i)}"

    # 200 random gpt-oss-20b router tokens (32 experts each)
    for t in range(200):
        vec = [f32_to_bits(rng.gauss(0.0, 2.0)) for _ in range(32)]
        want_l, want_i = router_top4_ref(vec, width=32)
        got_l, got_i = await run_one_token(dut, vec)
        assert (got_l, got_i) == (want_l, want_i), f"token {t} mismatch: got {(got_l, got_i)} want {(want_l, want_i)}"
