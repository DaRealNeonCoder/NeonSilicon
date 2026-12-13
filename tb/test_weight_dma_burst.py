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

from model.weight_dma_burst import burst_reads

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
    assert int(dut.desc_ready.value) == 1
    assert int(dut.done.value) == int(dut.out_valid.value) == int(dut.req_valid.value) == 0


async def run_burst_test(
    dut, num_beats, mem_latency, backpressure, seed, *, base_addr=0x1000,
    stride=32, stall_requests=False, hold_output=0, abort_at=None,
):
    rng = random.Random(seed)
    mem = {}

    def read(addr):
        return mem.setdefault(addr, rng.getrandbits(256))

    expected = burst_reads(read, base_addr, num_beats, stride)
    dut.desc_valid.value = 1
    dut.desc_base_addr.value = base_addr
    dut.desc_num_beats.value = num_beats
    dut.desc_stride.value = stride
    await RisingEdge(dut.clk)
    assert int(dut.desc_ready.value) == 1
    dut.desc_valid.value = 0

    # Compare pre-edge handshakes against independent transaction counts.
    # Responses are ordered, with one or more cycles of memory latency.
    pending = deque()
    issued = returned = consumed = 0
    peak = 0
    for cycle in range(num_beats * 10 + 200):
        ready = not stall_requests or rng.random() >= 0.35
        consume = cycle >= hold_output and (not backpressure or rng.random() >= backpressure)
        respond = bool(pending and pending[0][0] <= cycle)
        dut.req_ready.value = ready
        dut.out_ready.value = consume
        dut.rsp_valid.value = respond
        dut.rsp_rdata.value = pending.popleft()[1] if respond else 0
        await RisingEdge(dut.clk)

        done = consumed == num_beats
        assert int(dut.done.value) == done, (cycle, consumed, num_beats)
        assert int(dut.desc_ready.value) == done
        credits = issued - consumed
        request = issued < num_beats and credits < 16
        output = consumed < returned
        assert int(dut.req_valid.value) == request, (cycle, issued, credits)
        assert int(dut.out_valid.value) == output, (cycle, returned, consumed)
        if request:
            addr = int(dut.req_addr.value)
            assert addr == expected[issued].addr, (cycle, issued)
            if ready:
                pending.append((cycle + mem_latency, mem[addr]))
                issued += 1
        if output:
            beat = expected[consumed]
            assert int(dut.out_data.value) == beat.data, (cycle, consumed)
            assert int(dut.out_last.value) == beat.last, (cycle, consumed)
            consumed += int(consume)
        returned += int(respond)
        peak = max(peak, issued - consumed)
        if abort_at == cycle:
            # Reset also flushes the memory's pending responses.
            assert issued > returned > consumed
            await reset_dut(dut)
            return
        if done:
            assert issued == returned == consumed
            if hold_output:
                assert peak == 16
            await RisingEdge(dut.clk)
            assert int(dut.done.value) == 0
            return cycle + 1
    raise AssertionError(f"DMA timeout: {issued=} {returned=} {consumed=}")


@cocotb.test()
async def test_burst_full_rate_and_backpressure(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    # 1. Full-rate streaming with 12-cycle DRAM CAS latency: 64 beats should take ~78 cycles (~82% incl startup, ~100% steady-state)
    c_full = await run_burst_test(dut, num_beats=64, mem_latency=12, backpressure=0.0, seed=101)
    assert c_full <= 64 + 16, f"Expected pipelined streaming, took {c_full} cycles"

    # 2. Heavy random backpressure (40%) with 12-cycle DRAM CAS latency: 0 drops, bit-exact
    await run_burst_test(dut, num_beats=64, mem_latency=12, backpressure=0.40, seed=202)


@cocotb.test()
async def test_descriptor_edges_and_reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    await run_burst_test(dut, 0, 1, 0, 303)
    await run_burst_test(dut, 1, 1, 0, 304)
    await run_burst_test(dut, 19, 2, 0, 305, stride=0, hold_output=24)
    await run_burst_test(dut, 97, 7, 0.4, 306, base_addr=(1 << 36) - 64,
                         stride=48, stall_requests=True, hold_output=50)
    await run_burst_test(dut, 64, 5, 0, 307, hold_output=20, abort_at=10)
    await run_burst_test(dut, 33, 20, 0.3, 308, stall_requests=True)


def test_weight_dma_burst():
    sim = os.getenv("SIM", "verilator")
    runner = get_runner(sim)
    runner.build(
        sources=[REPO_ROOT / "rtl" / "mem" / "weight_dma_burst.sv"],
        hdl_toplevel="weight_dma_burst",
        parameters={"DATA_W": 256, "MAX_OUTSTANDING": 16},
        build_dir=str(REPO_ROOT / "tb" / "build" / "weight_dma_burst" / sim),
        always=True,
    )
    runner.test(
        hdl_toplevel="weight_dma_burst",
        test_module="tb.test_weight_dma_burst",
    )
