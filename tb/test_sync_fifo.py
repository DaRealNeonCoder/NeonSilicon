"""Cocotb + pytest testbench for sync_fifo."""

from collections import deque
import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer

from tb.grid_sim import run_sim

DATA_W = 32
DEPTH = 16
DATA_MASK = (1 << DATA_W) - 1


class FifoModel:
    """Cycle-accurate reference model for sync_fifo."""

    def __init__(self, depth: int = DEPTH):
        self.depth = depth
        self.q: deque[int] = deque()

    @property
    def wr_ready(self) -> int:
        return int(len(self.q) < self.depth)

    @property
    def rd_valid(self) -> int:
        return int(len(self.q) > 0)

    @property
    def rd_data(self) -> int | None:
        return self.q[0] if self.q else None

    @property
    def count(self) -> int:
        return len(self.q)

    def step(self, *, rst_n: int, wr_valid: int, wr_data: int, rd_ready: int) -> None:
        if not rst_n:
            self.q.clear()
            return

        wr_fire = bool(wr_valid and self.wr_ready)
        rd_fire = bool(rd_ready and self.rd_valid)

        if rd_fire:
            self.q.popleft()
        if wr_fire:
            self.q.append(wr_data & DATA_MASK)


async def step_cycle(
    dut,
    model: FifoModel,
    *,
    rst_n: int = 1,
    wr_valid: int = 0,
    wr_data: int = 0,
    rd_ready: int = 0,
    check: bool = True,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Drive inputs, check combinational outputs before posedge, then tick clk."""
    dut.clk.value = 0
    dut.rst_n.value = rst_n
    dut.wr_valid.value = wr_valid
    dut.wr_data.value = wr_data & DATA_MASK
    dut.rd_ready.value = rd_ready
    await Timer(5, unit="ns")

    obs_wr_ready = None
    obs_rd_valid = None
    obs_rd_data = None
    obs_count = None

    if check:
        obs_wr_ready = int(dut.wr_ready.value)
        obs_rd_valid = int(dut.rd_valid.value)
        obs_count = int(dut.count.value)
        assert obs_wr_ready == model.wr_ready
        assert obs_rd_valid == model.rd_valid
        assert obs_count == model.count
        if model.rd_valid:
            obs_rd_data = int(dut.rd_data.value)
            assert obs_rd_data == model.rd_data

    dut.clk.value = 1
    await Timer(5, unit="ns")
    model.step(rst_n=rst_n, wr_valid=wr_valid, wr_data=wr_data, rd_ready=rd_ready)
    return obs_wr_ready, obs_rd_valid, obs_rd_data, obs_count


async def reset_dut(dut, model: FifoModel, cycles: int = 2) -> None:
    for idx in range(cycles):
        await step_cycle(dut, model, rst_n=0, check=(idx > 0))


@cocotb.test()
async def test_directed_fill_and_drain(dut):
    model = FifoModel()
    await reset_dut(dut, model)

    # Reading while empty must not underflow.
    wr_ready, rd_valid, _, count = await step_cycle(dut, model, rd_ready=1)
    assert (wr_ready, rd_valid, count) == (1, 0, 0)

    # Fill to full capacity.
    payloads = [0xA500_0000 | i for i in range(DEPTH)]
    for i, val in enumerate(payloads):
        wr_ready, rd_valid, _, count = await step_cycle(dut, model, wr_valid=1, wr_data=val)
        assert wr_ready == 1
        assert rd_valid == int(i > 0)
        assert count == i

    # Writing while full without reading must be ignored (no overflow / overwrite).
    wr_ready, rd_valid, _, count = await step_cycle(
        dut, model, wr_valid=1, wr_data=0xDEAD_BEEF, rd_ready=0
    )
    assert (wr_ready, rd_valid, count) == (0, 1, DEPTH)

    # Drain all items and check strict FIFO ordering.
    for i, exp in enumerate(payloads):
        wr_ready, rd_valid, rd_data, count = await step_cycle(dut, model, rd_ready=1)
        assert rd_valid == 1
        assert wr_ready == int(i > 0)
        assert count == DEPTH - i
        assert rd_data == exp

    # Confirm empty after drain.
    wr_ready, rd_valid, _, count = await step_cycle(dut, model)
    assert (wr_ready, rd_valid, count) == (1, 0, 0)


@cocotb.test()
async def test_simultaneous_push_pop(dut):
    model = FifoModel()
    await reset_dut(dut, model)

    # Simultaneous wr_valid & rd_ready while empty: only write fires.
    await step_cycle(dut, model, wr_valid=1, wr_data=0x1000, rd_ready=1)
    assert model.count == 1

    # Stream simultaneous push + pop across multiple pointer wraparounds.
    for i in range(1, 2 * DEPTH + 6):
        await step_cycle(dut, model, wr_valid=1, wr_data=0x1000 + i, rd_ready=1)
        assert model.count == 1

    # Push up to DEPTH - 1, then exercise simultaneous push + pop near full.
    for i in range(DEPTH - 2):
        await step_cycle(dut, model, wr_valid=1, wr_data=0x2000 + i)
    assert model.count == DEPTH - 1

    for i in range(6):
        await step_cycle(dut, model, wr_valid=1, wr_data=0x3000 + i, rd_ready=1)
        assert model.count == DEPTH - 1

    # Fill the last slot, then assert wr_valid & rd_ready while full:
    # wr_ready == 0 so only pop fires and count drops to DEPTH - 1.
    await step_cycle(dut, model, wr_valid=1, wr_data=0x4000)
    assert model.count == DEPTH
    wr_ready, rd_valid, _, count = await step_cycle(
        dut, model, wr_valid=1, wr_data=0xBAD0_BAD0, rd_ready=1
    )
    assert (wr_ready, rd_valid, count) == (0, 1, DEPTH)
    assert model.count == DEPTH - 1

    # Drain everything cleanly.
    while model.count > 0:
        await step_cycle(dut, model, rd_ready=1)
    wr_ready, rd_valid, _, count = await step_cycle(dut, model)
    assert (wr_ready, rd_valid, count) == (1, 0, 0)


@cocotb.test()
async def test_random_backpressure_soak(dut):
    rng = random.Random(202612)
    model = FifoModel()
    await reset_dut(dut, model)

    phases = [
        (0.85, 0.25, 160),  # push-heavy (hits full)
        (0.50, 0.50, 200),  # balanced churn + wraparound
        (0.25, 0.85, 160),  # pop-heavy (hits empty)
        (0.65, 0.65, 200),  # high-rate simultaneous traffic
    ]
    for p_wr, p_rd, cycles in phases:
        for _ in range(cycles):
            wr_valid = int(rng.random() < p_wr)
            rd_ready = int(rng.random() < p_rd)
            wr_data = rng.getrandbits(DATA_W)
            await step_cycle(dut, model, wr_valid=wr_valid, wr_data=wr_data, rd_ready=rd_ready)

    # Final drain.
    while model.count > 0:
        await step_cycle(dut, model, rd_ready=1)
    wr_ready, rd_valid, _, count = await step_cycle(dut, model)
    assert (wr_ready, rd_valid, count) == (1, 0, 0)


@cocotb.test()
async def test_mid_occupancy_reset(dut):
    model = FifoModel()
    await reset_dut(dut, model)

    # Advance wr_ptr and rd_ptr so wr_ptr wraps past rd_ptr with non-zero occupancy.
    for i in range(12):
        await step_cycle(dut, model, wr_valid=1, wr_data=0x5000 + i)
    for _ in range(8):
        await step_cycle(dut, model, rd_ready=1)
    for i in range(10):
        await step_cycle(dut, model, wr_valid=1, wr_data=0x6000 + i)
    assert model.count == 14

    # Assert synchronous reset mid-occupancy with active handshakes.
    await step_cycle(dut, model, rst_n=0, wr_valid=1, wr_data=0xDEAD_0001, rd_ready=1)
    wr_ready, rd_valid, _, count = await step_cycle(
        dut, model, rst_n=0, wr_valid=1, wr_data=0xDEAD_0002, rd_ready=1
    )
    assert (wr_ready, rd_valid, count) == (1, 0, 0)

    # Verify clean empty state and fresh fill/drain after reset.
    wr_ready, rd_valid, _, count = await step_cycle(dut, model)
    assert (wr_ready, rd_valid, count) == (1, 0, 0)

    for i in range(DEPTH):
        await step_cycle(dut, model, wr_valid=1, wr_data=0x7000 + i)
    assert model.count == DEPTH
    while model.count > 0:
        await step_cycle(dut, model, rd_ready=1)
    wr_ready, rd_valid, _, count = await step_cycle(dut, model)
    assert (wr_ready, rd_valid, count) == (1, 0, 0)


def test_sync_fifo(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sim = os.getenv("SIM", "verilator")
    build_args = ["-Wall", "-Wno-TIMESCALEMOD"] if sim == "verilator" else []
    run_sim(
        tmp_path,
        "tb.test_sync_fifo",
        "sync_fifo",
        sim=sim,
        sources=[root / "rtl/common/sync_fifo.sv"],
        parameters={"DATA_W": DATA_W, "DEPTH": DEPTH},
        timescale=("1ns", "1ps"),
        build_args=build_args,
    )
