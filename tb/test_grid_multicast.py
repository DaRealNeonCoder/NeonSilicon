"""Cycle and transaction checks for lockstep Grid reads."""

import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer
from cocotb_tools.runner import get_runner
import pytest

from model.grid_multicast import GridMulticast
from tb.grid_sim import run_grid


@cocotb.test()
async def lockstep(dut):
    count = len(dut.valid)
    full = (1 << count) - 1
    model = GridMulticast(count)
    rng = random.Random(703 + count)

    async def cycle(valid, addresses, req_ready, rst_n=True):
        dut.clk.value = 0
        dut.rst_n.value = rst_n
        dut.valid.value = valid
        dut.addr.value = sum(a << (38 * i) for i, a in enumerate(addresses))
        dut.req_ready.value = req_ready
        await Timer(5, unit="ns")
        expected = model.step(rst_n, valid, addresses, req_ready)
        accepted = None
        if rst_n:
            actual = tuple(int(signal.value) for signal in
                           (dut.ready, dut.req_valid, dut.req_addr, dut.mismatch))
            assert actual == expected, (valid, addresses, req_ready)
            ready, request, address, _ = actual
            if request and req_ready:
                assert valid & ready == full
                assert addresses == [address] * count
                accepted = address
            else:
                assert ready == 0
        dut.clk.value = 1
        await Timer(5, unit="ns")
        return accepted

    idle = [0] * count
    await cycle(0, idle, False, rst_n=False)
    # Reset aborts a stalled request. Exercise the MSB of each reader's address.
    await cycle(full, [17] * count, False)
    await cycle(0, idle, False, rst_n=False)
    for lane in range(count):
        bad = idle.copy()
        bad[lane] = 1 << 37
        await cycle(full ^ (1 << lane), bad, True)
        await cycle(full, bad, False)
        await cycle(full, bad, True)
        # Fault injection: replace the conflicting input to check sticky lockout
        # even when the addresses agree again.
        await cycle(full, idle, True)
        await cycle(0, idle, False, rst_n=False)
        assert await cycle(full, idle, True) == 0

    # Each reader holds its offer until all readers and the sink transfer.
    # Include back-to-back issues, repeated addresses, skew and long stalls.
    stripes = [0, (1 << 38) - 1, 42, 42] + [rng.getrandbits(38) for _ in range(256)]
    observed = []
    for index, stripe in enumerate(stripes):
        delays = [0] * count if index < 4 else [rng.randrange(6) for _ in range(count)]
        for age in range(128):
            valid = sum((age >= delay) << i for i, delay in enumerate(delays))
            addresses = [stripe if age >= delay else rng.getrandbits(38) for delay in delays]
            ready = index < 4 or (age >= (32 if index == 4 else 0) and rng.random() < 0.45)
            accepted = await cycle(valid, addresses, ready)
            if accepted is not None:
                observed.append(accepted)
                break
        else:
            raise AssertionError(f"stripe {index} timed out")
    assert await cycle(0, idle, True) is None
    assert observed == stripes


@pytest.mark.parametrize("count", [2, 4])
def test_grid_multicast(tmp_path, count):
    sim = os.getenv("SIM", "verilator")
    sources = [Path(__file__).resolve().parents[1] / "rtl/mem/grid_multicast.sv"]
    if sim == "verilator":
        run_grid(tmp_path, "tb.test_grid_multicast", "grid_multicast", sources,
                 parameters={"C": count})
        return
    runner = get_runner(sim)
    runner.build(
        sources=sources,
        hdl_toplevel="grid_multicast",
        parameters={"C": count},
        build_dir=tmp_path,
        timescale=("1ns", "1ps"),
    )
    runner.test(hdl_toplevel="grid_multicast", test_module="tb.test_grid_multicast")
