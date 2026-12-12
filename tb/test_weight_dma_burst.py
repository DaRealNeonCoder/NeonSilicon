"""Cocotb + pytest testbench for rtl/mem/weight_dma_burst.sv."""

from __future__ import annotations

import os
import random
from collections import deque
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from cocotb_tools.runner import get_runner

REPO_ROOT = Path(__file__).resolve().parent.parent


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.desc_valid.value = 0
    dut.desc_base_addr.value = 0
    dut.desc_num_beats.value = 0
    dut.desc_stride.value = 0
    dut.req_ready.value = 1
    dut.rsp_valid.value = 0
    dut.rsp_rdata.value = 0
    dut.out_ready.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_burst_test(dut, num_beats: int, mem_latency: int, backpressure: float, seed: int):
    rng = random.Random(seed)
    base_addr = 0x1000
    stride = 32  # 256-bit beat = 32 bytes
    mem = {base_addr + i * stride: rng.getrandbits(256) for i in range(num_beats)}

    # Fixed-latency pipelined DRAM read return queue
    pipe = deque([(0, 0)] * mem_latency)
    got = []
    done_seen = 0
    cycles = 0

    dut.desc_valid.value = 1
    dut.desc_base_addr.value = base_addr
    dut.desc_num_beats.value = num_beats
    dut.desc_stride.value = stride
    await RisingEdge(dut.clk)
    assert int(dut.desc_ready.value) == 1
    dut.desc_valid.value = 0

    while not done_seen:
        dut.out_ready.value = 0 if (backpressure > 0 and rng.random() < backpressure) else 1
        dut.req_ready.value = 1

        # Drive response from head of memory latency pipe
        rv, rd = pipe[0]
        dut.rsp_valid.value = rv
        dut.rsp_rdata.value = rd

        await RisingEdge(dut.clk)
        cycles += 1

        # Advance memory latency pipe
        pipe.popleft()
        if int(dut.req_valid.value) and int(dut.req_ready.value):
            addr = int(dut.req_addr.value)
            pipe.append((1, mem[addr]))
        else:
            pipe.append((0, 0))

        if int(dut.out_valid.value) and int(dut.out_ready.value):
            got.append((int(dut.out_data.value), int(dut.out_last.value)))
        if int(dut.done.value):
            done_seen = 1
        assert cycles < num_beats * 10 + 200, "Timeout waiting for burst DMA"

    assert len(got) == num_beats
    for i, (data, last) in enumerate(got):
        assert data == mem[base_addr + i * stride], f"Beat {i} data mismatch"
        assert last == (1 if i == num_beats - 1 else 0), f"Beat {i} last mismatch"
    return cycles


@cocotb.test()
async def test_burst_full_rate_and_backpressure(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    # 1. Full-rate streaming with 12-cycle DRAM CAS latency: 64 beats should take ~78 cycles (~82% incl startup, ~100% steady-state)
    c_full = await run_burst_test(dut, num_beats=64, mem_latency=12, backpressure=0.0, seed=101)
    assert c_full <= 64 + 16, f"Expected pipelined streaming, took {c_full} cycles"

    # 2. Heavy random backpressure (40%) with 12-cycle DRAM CAS latency: 0 drops, bit-exact
    await run_burst_test(dut, num_beats=64, mem_latency=12, backpressure=0.40, seed=202)


def test_weight_dma_burst():
    sim = os.getenv("SIM", "verilator")
    runner = get_runner(sim)
    runner.build(
        sources=[REPO_ROOT / "rtl" / "mem" / "weight_dma_burst.sv"],
        hdl_toplevel="weight_dma_burst",
        parameters={"DATA_W": 256, "MAX_OUTSTANDING": 16},
        build_dir=str(REPO_ROOT / "tb" / "build" / "weight_dma_burst"),
        always=True,
    )
    runner.test(
        hdl_toplevel="weight_dma_burst",
        test_module="tb.test_weight_dma_burst",
    )
