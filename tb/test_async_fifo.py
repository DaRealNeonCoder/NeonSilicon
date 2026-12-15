"""cocotb verification of rtl/common/async_fifo.sv across unrelated clocks."""

from __future__ import annotations

import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import Combine, FallingEdge, Timer, with_timeout
import pytest

from tb.grid_sim import run_sim

ROOT = Path(__file__).resolve().parents[1]
FIFO_SRC = ROOT / "rtl" / "common" / "async_fifo.sv"


def _make_payload(count: int, data_w: int, seed: int) -> list[int]:
    """Generate corner-case words followed by deterministic pseudo-random data."""
    rng = random.Random(seed)
    mask = (1 << data_w) - 1
    corners = [
        0,
        mask,
        int("a" * ((data_w + 3) // 4), 16) & mask,
        int("5" * ((data_w + 3) // 4), 16) & mask,
    ]
    for bit in range(min(data_w, 32)):
        corners.append((1 << bit) & mask)
        corners.append((~(1 << bit)) & mask)
    items = [corners[i % len(corners)] if i < len(corners) else rng.getrandbits(data_w)
             for i in range(count)]
    return items


async def _reset_fifo(dut, wr_period_ns: int, rd_period_ns: int) -> None:
    """Start independent clocks, assert async resets, and release cleanly."""
    cocotb.start_soon(Clock(dut.wr_clk, wr_period_ns, unit="ns").start())
    cocotb.start_soon(Clock(dut.rd_clk, rd_period_ns, unit="ns").start())

    dut.wr_rst_n.value = 0
    dut.rd_rst_n.value = 0
    dut.wr_valid.value = 0
    dut.wr_data.value = 0
    dut.rd_ready.value = 0

    await Timer(max(wr_period_ns, rd_period_ns) * 5, unit="ns")

    async def release_wr():
        await FallingEdge(dut.wr_clk)
        dut.wr_rst_n.value = 1
        await FallingEdge(dut.wr_clk)
        await FallingEdge(dut.wr_clk)

    async def release_rd():
        await FallingEdge(dut.rd_clk)
        dut.rd_rst_n.value = 1
        await FallingEdge(dut.rd_clk)
        await FallingEdge(dut.rd_clk)

    await Combine(cocotb.start_soon(release_wr()), cocotb.start_soon(release_rd()))
    assert int(dut.wr_ready.value) == 1, "FIFO should not be full after reset"
    assert int(dut.rd_valid.value) == 0, "FIFO should be empty after reset"


async def _run_stress_stream(
    dut,
    items: list[int],
    wr_prob_fn,
    rd_prob_fn,
    seed: int,
) -> None:
    """Drive randomized valid/ready streams on both clock domains and check exact delivery."""
    data_w = len(dut.wr_data)
    wr_rng = random.Random(seed)
    rd_rng = random.Random(seed ^ 0x9E3779B9)
    sent: list[int] = []
    received: list[int] = []

    async def writer() -> None:
        await FallingEdge(dut.wr_clk)
        idx = 0
        holding = False
        held_val = 0
        prev_valid = False
        prev_val = 0
        prev_ready = False
        cyc = 0
        while idx < len(items) or holding:
            if prev_valid and prev_ready:
                sent.append(prev_val)
                holding = False

            ready_now = int(dut.wr_ready.value) == 1
            if holding:
                next_valid = True
                next_val = held_val
            elif idx < len(items) and wr_rng.random() < wr_prob_fn(cyc):
                next_valid = True
                next_val = items[idx]
                idx += 1
                holding = True
                held_val = next_val
            else:
                next_valid = False
                next_val = wr_rng.getrandbits(data_w)

            dut.wr_valid.value = 1 if next_valid else 0
            dut.wr_data.value = next_val
            prev_valid = next_valid
            prev_val = next_val
            prev_ready = ready_now
            cyc += 1
            await FallingEdge(dut.wr_clk)

        if prev_valid and prev_ready:
            sent.append(prev_val)
        dut.wr_valid.value = 0
        dut.wr_data.value = 0

    async def reader() -> None:
        await FallingEdge(dut.rd_clk)
        prev_stalled_val = None
        cyc = 0
        idle_cycles = 0
        while len(received) < len(items) or idle_cycles < 10:
            valid_now = int(dut.rd_valid.value) == 1
            data_now = int(dut.rd_data.value) if valid_now else 0
            if valid_now and prev_stalled_val is not None:
                assert data_now == prev_stalled_val, (
                    f"rd_data mutated under backpressure: {prev_stalled_val:#x} != {data_now:#x}"
                )
            elif not valid_now:
                assert prev_stalled_val is None, "rd_valid dropped before rd_ready"

            ready_next = True if len(received) >= len(items) else (rd_rng.random() < rd_prob_fn(cyc))
            dut.rd_ready.value = 1 if ready_next else 0

            accepted_this_cycle = valid_now and ready_next
            if accepted_this_cycle:
                received.append(data_now)
                prev_stalled_val = None
            elif valid_now:
                prev_stalled_val = data_now
            else:
                prev_stalled_val = None

            if len(received) > len(items):
                raise AssertionError(f"Duplicate/extra read: {len(received)} > {len(items)}")
            if len(received) == len(items) and not accepted_this_cycle:
                assert not valid_now, f"Extra rd_valid asserted with data {data_now:#x}"
                idle_cycles += 1
            cyc += 1
            await FallingEdge(dut.rd_clk)

        dut.rd_ready.value = 0

    await with_timeout(
        Combine(cocotb.start_soon(writer()), cocotb.start_soon(reader())),
        500,
        "us",
    )
    assert sent == items, "Writer sent sequence mismatch"
    assert received == items, (
        f"FIFO delivery mismatch: sent {len(items)}, got {len(received)}"
    )
    # Wait for CDC pointer sync to settle back to empty / not-full
    for _ in range(6):
        await FallingEdge(dut.wr_clk)
    assert int(dut.wr_ready.value) == 1, "FIFO should not be full after full drain"
    assert int(dut.rd_valid.value) == 0, "FIFO should remain empty after full drain"


@cocotb.test()
async def test_full_empty_boundaries(dut):
    """Fill to exact DEPTH, block overflow writes, drain to empty, block underflow reads."""
    depth = int(os.environ.get("FIFO_DEPTH", "16"))
    data_w = len(dut.wr_data)
    await _reset_fifo(dut, wr_period_ns=7, rd_period_ns=11)

    items = _make_payload(depth, data_w, seed=101)
    poison = int("deadbeef" * ((data_w + 31) // 32), 16) & ((1 << data_w) - 1)

    # 1. Fill exactly DEPTH entries while rd_ready=0
    dut.rd_ready.value = 0
    await FallingEdge(dut.wr_clk)
    for idx, val in enumerate(items):
        assert int(dut.wr_ready.value) == 1, f"Unexpected full at entry {idx}/{depth}"
        dut.wr_valid.value = 1
        dut.wr_data.value = val
        await FallingEdge(dut.wr_clk)

    # Must now be full (wr_ready == 0)
    assert int(dut.wr_ready.value) == 0, f"Expected full after writing {depth} entries"

    # 2. Attempt writes while full; verify none are accepted
    for _ in range(5):
        dut.wr_valid.value = 1
        dut.wr_data.value = poison
        await FallingEdge(dut.wr_clk)
        assert int(dut.wr_ready.value) == 0, "wr_ready rose while reader was stalled"
    dut.wr_valid.value = 0
    dut.wr_data.value = 0

    # 3. Wait for write pointer CDC sync to reach read domain, then drain all DEPTH entries
    for _ in range(4):
        await FallingEdge(dut.rd_clk)
    assert int(dut.rd_valid.value) == 1, "Expected rd_valid=1 after filling FIFO"

    got = []
    dut.rd_ready.value = 1
    for _ in range(depth):
        assert int(dut.rd_valid.value) == 1, f"Unexpected empty after {len(got)}/{depth} reads"
        got.append(int(dut.rd_data.value))
        await FallingEdge(dut.rd_clk)

    assert got == items, f"Boundary drain mismatch: got {got} != want {items}"
    assert int(dut.rd_valid.value) == 0, f"Expected empty after reading {depth} entries"

    # 4. Hold rd_ready=1 while empty; verify rd_valid remains 0
    for _ in range(5):
        await FallingEdge(dut.rd_clk)
        assert int(dut.rd_valid.value) == 0, "Phantom rd_valid while FIFO empty"
    dut.rd_ready.value = 0

    # 5. Verify wr_ready recovers after CDC sync
    for _ in range(4):
        await FallingEdge(dut.wr_clk)
    assert int(dut.wr_ready.value) == 1, "wr_ready failed to recover after drain"


@cocotb.test()
async def test_stress_7ns_wr_11ns_rd(dut):
    """7 ns write clock vs 11 ns read clock with full stress and random backpressure."""
    data_w = len(dut.wr_data)
    await _reset_fifo(dut, wr_period_ns=7, rd_period_ns=11)
    items = _make_payload(1200, data_w, seed=2026)

    def wr_prob(cyc: int) -> float:
        if cyc < 350:
            return 0.95  # fast writer -> full stress
        if cyc < 800:
            return 0.65  # mixed random valid/ready
        return 0.0 if (cyc % 40) < 12 else 0.85  # bursty pauses

    def rd_prob(cyc: int) -> float:
        if cyc < 250:
            return 0.30  # slow reader -> full stress
        if cyc < 700:
            return 0.55  # mixed random valid/ready
        return 0.0 if (cyc % 35) < 15 else 0.90  # stall bursts

    await _run_stress_stream(dut, items, wr_prob, rd_prob, seed=711)


@cocotb.test()
async def test_stress_13ns_wr_5ns_rd(dut):
    """13 ns write clock vs 5 ns read clock with empty stress and random backpressure."""
    data_w = len(dut.wr_data)
    await _reset_fifo(dut, wr_period_ns=13, rd_period_ns=5)
    items = _make_payload(1200, data_w, seed=4099)

    def wr_prob(cyc: int) -> float:
        if cyc < 300:
            return 0.35  # slow sporadic writer -> empty stress
        if cyc < 750:
            return 0.70  # mixed random valid/ready
        return 0.0 if (cyc % 30) < 10 else 1.0  # bursty writes

    def rd_prob(cyc: int) -> float:
        if cyc < 300:
            return 0.95  # fast eager reader -> empty stress
        if cyc < 750:
            return 0.40  # backpressure from downstream
        return 0.0 if (cyc % 50) < 25 else 0.85  # long downstream stalls (fills FIFO)

    await _run_stress_stream(dut, items, wr_prob, rd_prob, seed=1305)


@pytest.mark.parametrize(("data_w", "depth"), [(32, 16), (64, 2)])
def test_async_fifo(tmp_path, data_w, depth):
    """pytest entry point: run cocotb tests under SIM (verilator or icarus)."""
    sim = os.environ.get("SIM", "verilator")
    run_sim(
        tmp_path,
        "tb.test_async_fifo",
        "async_fifo",
        [FIFO_SRC],
        sim=sim,
        parameters={"DATA_W": data_w, "DEPTH": depth},
        timescale=("1ns", "1ps"),
        extra_env={"FIFO_DEPTH": str(depth)},
    )
