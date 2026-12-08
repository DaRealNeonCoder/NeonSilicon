"""cocotb verification of rtl/attn/online_softmax_sink.sv against model/softmax.py."""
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

from model.softmax import OnlineSoftmaxSinkModel, f32_to_u32


async def _reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.use_sink.value = 0
    dut.score_valid.value = 0
    dut.finalize.value = 0
    dut.score_in.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def _start(dut, mdl: OnlineSoftmaxSinkModel, use_sink: bool, sink_bits: int = 0):
    while not int(dut.ready.value):
        await FallingEdge(dut.clk)
    dut.start.value = 1
    dut.use_sink.value = 1 if use_sink else 0
    dut.score_in.value = sink_bits & 0xFFFFFFFF
    await FallingEdge(dut.clk)
    dut.start.value = 0
    dut.use_sink.value = 0
    mdl.start(use_sink=use_sink, sink_logit_bits=sink_bits)


async def _step(dut, mdl: OnlineSoftmaxSinkModel, score_bits: int):
    while not int(dut.ready.value):
        await FallingEdge(dut.clk)
    dut.score_valid.value = 1
    dut.score_in.value = score_bits & 0xFFFFFFFF
    await FallingEdge(dut.clk)
    dut.score_valid.value = 0
    want = mdl.step(score_bits)
    for _ in range(25):
        if int(dut.step_valid.value):
            got = (
                int(dut.scale_old.value),
                int(dut.weight_t.value),
                int(dut.m_out.value),
                int(dut.l_out.value),
            )
            assert got == want, f"step mismatch for score={score_bits:#010x}: got={tuple(hex(x) for x in got)} want={tuple(hex(x) for x in want)}"
            return
        await FallingEdge(dut.clk)
    raise AssertionError("Timed out waiting for step_valid")


async def _finalize(dut, mdl: OnlineSoftmaxSinkModel):
    while not int(dut.ready.value):
        await FallingEdge(dut.clk)
    dut.finalize.value = 1
    await FallingEdge(dut.clk)
    dut.finalize.value = 0
    want = mdl.finalize()
    for _ in range(30):
        if int(dut.inv_l_valid.value):
            got = int(dut.inv_l.value)
            assert got == want, f"finalize mismatch: got={got:#010x} want={want:#010x}"
            return
        await FallingEdge(dut.clk)
    raise AssertionError("Timed out waiting for inv_l_valid")


@cocotb.test()
async def test_online_softmax_sink_directed_and_random(dut):
    await _reset(dut)
    mdl = OnlineSoftmaxSinkModel()
    rng = random.Random(2026)

    # 1. Directed sequences with sink: monotonic up, monotonic down, large gaps, ties, -0.0
    directed_sink = [
        (0.0, [-1.0, 0.0, 1.0, 2.0, 3.0]),
        (5.0, [4.0, 3.0, 2.0, -25.0, 5.0, 5.0]),
        (-10.0, [-50.0, -40.0, -30.0, 0.0, 20.0]),
        (1.5, [0.0, -0.0, 1.5, 1.5001, -100.0, 30.0]),
    ]
    for sink_f, seq in directed_sink:
        await _start(dut, mdl, use_sink=True, sink_bits=f32_to_u32(sink_f))
        for s in seq:
            await _step(dut, mdl, f32_to_u32(s))
        await _finalize(dut, mdl)

    # 2. No-sink mode (MoE Top-4 router softmax)
    for _ in range(30):
        await _start(dut, mdl, use_sink=False)
        seq = [rng.gauss(0.0, 2.5) for _ in range(4)]
        for s in seq:
            await _step(dut, mdl, f32_to_u32(s))
        await _finalize(dut, mdl)

    # 3. Longer random attention sequences with sink
    for _ in range(15):
        sink_f = rng.uniform(-5.0, 8.0)
        await _start(dut, mdl, use_sink=True, sink_bits=f32_to_u32(sink_f))
        for _ in range(32):
            await _step(dut, mdl, f32_to_u32(rng.gauss(0.0, 4.0)))
        await _finalize(dut, mdl)
