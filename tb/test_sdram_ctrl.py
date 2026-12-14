"""cocotb verification of rtl/mem/sdram_ctrl.sv against model/sdram.py.

The Python chip model drives DQ and raises on any timing violation, so this
testbench is a protocol checker as well as a data check.  Expected memory is
maintained independently from the address map in docs/SDRAM.md.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.sdram import SdramChip, decode_addr
from tb.grid_sim import run_sim

CLK_NS = 10
ADDR_SPACE = 1 << 25


class Harness:
    """One coroutine steps the chip model and drives the controller together."""

    def __init__(self, dut):
        self.dut = dut
        self.chip = SdramChip()
        self.cycles = 0
        self.rsp = None
        self.issued_reads = 0
        self.rsp_count = 0

    async def step(self):
        await FallingEdge(self.dut.clk)
        self.cycles += 1
        d = self.dut
        cmd = int(d.sd_cmd.value)
        ba = int(d.sd_ba.value)
        a = int(d.sd_a.value)
        dqm = int(d.sd_dqm.value)
        dq_in = int(d.sd_dq_out.value) if int(d.sd_dq_oe.value) else 0
        # Raises SdramTimingError on any illegal command or spacing.
        dq = self.chip.step(cmd, ba=ba, a=a, dqm=dqm, dq_in=dq_in)
        d.sd_dq_in.value = dq if dq is not None else 0

        self.rsp = None
        if int(d.rsp_valid.value):
            self.rsp = int(d.rsp_rdata.value)
            self.rsp_count += 1
            assert self.rsp_count <= self.issued_reads, "response without a read"

    async def txn(self, addr: int, we: bool = False, wdata: int = 0, be: int = 0xF):
        d = self.dut
        while True:
            await self.step()
            if int(d.req_ready.value):
                break
        d.req_valid.value = 1
        d.req_we.value = 1 if we else 0
        d.req_addr.value = addr & (ADDR_SPACE - 1)
        d.req_wdata.value = wdata & 0xFFFFFFFF
        d.req_be.value = be & 0xF
        if not we:
            self.issued_reads += 1
        await self.step()
        d.req_valid.value = 0
        d.req_we.value = 0
        d.req_wdata.value = 0
        d.req_be.value = 0
        if we:
            return None
        while True:
            await self.step()
            if self.rsp is not None:
                return self.rsp


async def _reset(dut):
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.rst_n.value = 0
    dut.req_valid.value = 0
    dut.req_we.value = 0
    dut.req_addr.value = 0
    dut.req_wdata.value = 0
    dut.req_be.value = 0
    dut.sd_dq_in.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1


async def _wait_ready(h: Harness, limit: int = 40):
    for _ in range(limit):
        await h.step()
        if int(h.dut.req_ready.value):
            return
    raise AssertionError("controller never became ready")


def _write_bytes(cur: int, val: int, be: int) -> int:
    out = cur
    for b in range(4):
        if be & (1 << b):
            out = (out & ~(0xFF << (8 * b))) | (val & (0xFF << (8 * b)))
    return out


@cocotb.test()
async def test_sdram_reset_and_init(dut):
    await _reset(dut)
    h = Harness(dut)
    await _wait_ready(h)
    assert h.chip.stats["MRS"] == 1, "controller must issue exactly one MRS"
    assert h.chip.cl == 2, f"CAS latency programmed {h.chip.cl}, want 2"


@cocotb.test()
async def test_sdram_directed(dut):
    await _reset(dut)
    h = Harness(dut)
    await _wait_ready(h)
    expected: dict[int, int] = {}

    addrs = [0x000000, 0x000004, 0x000008, 0x00000C, 0x002000, 0x004000, 0x00FFF0, 0x1FFFFC]
    vals = [0xDEADBEEF, 0x11223344, 0x55667788, 0x99AABBCC,
            0x0F1E2D3C, 0xCAFEBABE, 0x12345678, 0x87654321]
    for addr, val in zip(addrs, vals):
        await h.txn(addr, we=True, wdata=val)
        expected[addr >> 2] = val

    for addr, val in zip(addrs, vals):
        got = await h.txn(addr)
        assert got == expected[addr >> 2], f"addr {addr:#x}: got {got:#010x} want {val:#010x}"

    # The chip stored each word where the spec says it should (maps bank/row/col).
    for addr, val in zip(addrs, vals):
        _, bank, row, colw = decode_addr(addr)
        lo = h.chip.peek(bank, row, 2 * colw)
        hi = h.chip.peek(bank, row, 2 * colw + 1)
        assert (hi << 16) | lo == val, f"chip placement at addr {addr:#x} wrong"

    # Byte enables: write bytes 1 and 3 only.
    base = 0x000040
    await h.txn(base, we=True, wdata=0xA5A5A5A5)
    expected[base >> 2] = 0xA5A5A5A5
    await h.txn(base, we=True, wdata=0xFF00FF00, be=0b1010)
    expected[base >> 2] = _write_bytes(expected[base >> 2], 0xFF00FF00, 0b1010)
    got = await h.txn(base)
    assert got == expected[base >> 2], f"byte-enable read {got:#010x} != {expected[base >> 2]:#010x}"
    _, bank, row, colw = decode_addr(base)
    lo = h.chip.peek(bank, row, 2 * colw)
    hi = h.chip.peek(bank, row, 2 * colw + 1)
    assert (hi << 16) | lo == expected[base >> 2]

    # Reads of never-written memory return the chip model's power-up value.
    assert await h.txn(0x010000) == 0


@cocotb.test()
async def test_sdram_row_hit_and_miss(dut):
    await _reset(dut)
    h = Harness(dut)
    await _wait_ready(h)
    base = 0x000200
    for i in range(16):
        await h.txn(base + 4 * i, we=True, wdata=0x1000 + i)
    act_before = h.chip.stats["ACT"]
    for i in range(16):
        got = await h.txn(base + 4 * i)
        assert got == 0x1000 + i
    # Walking a row must not re-activate the bank for every word.
    assert h.chip.stats["ACT"] - act_before == 0, "row hits still re-activated"

    await h.txn(0x008000, we=True, wdata=0xABC)
    assert await h.txn(0x008000) == 0xABC
    assert await h.txn(base + 4 * 7) == 0x1007


@cocotb.test()
async def test_sdram_random_soak(dut):
    await _reset(dut)
    h = Harness(dut)
    await _wait_ready(h)
    rng = np.random.default_rng(20261209)
    region_words = (4 << 20) >> 2
    expected: dict[int, int] = {}

    # Preload so reads never depend on undefined power-up contents.
    for _ in range(200):
        addr = int(rng.integers(0, region_words)) * 4
        val = int(rng.integers(0, 1 << 32))
        await h.txn(addr, we=True, wdata=val)
        expected[addr >> 2] = val

    reads = writes = 0
    for _ in range(1200):
        addr = int(rng.integers(0, region_words)) * 4
        if rng.random() < 0.4:
            val = int(rng.integers(0, 1 << 32))
            be = int(rng.integers(0, 16)) if rng.random() < 0.2 else 0xF
            await h.txn(addr, we=True, wdata=val, be=be)
            expected[addr >> 2] = _write_bytes(expected.get(addr >> 2, 0), val, be)
            writes += 1
        else:
            want = expected.get(addr >> 2, 0)
            got = await h.txn(addr)
            assert got == want, (
                f"addr {addr:#x}: got {got:#010x} want {want:#010x} "
                f"after {reads} reads {writes} writes"
            )
            reads += 1
    assert reads > 0 and writes > 0
    assert h.chip.stats["REF"] >= 5, f"only {h.chip.stats['REF']} refreshes"
    dut._log.info(
        f"sdram random soak: {reads} reads, {writes} writes, {h.cycles} cycles, "
        f"{h.chip.stats['REF']} REF, {h.chip.stats['ACT']} ACT, "
        f"{h.chip.stats['PRE']} PRE, 0 timing violations"
    )


@cocotb.test()
async def test_sdram_refresh_under_load(dut):
    await _reset(dut)
    h = Harness(dut)
    await _wait_ready(h)
    base = 0x0020000
    for i in range(32):
        await h.txn(base + 4 * i, we=True, wdata=i * 0x01010101)
    start_ref = h.chip.stats["REF"]
    # Hammer reads for long enough to force several refresh intervals.
    for i in range(400):
        addr = base + 4 * (i % 32)
        got = await h.txn(addr)
        assert got == (i % 32) * 0x01010101
    assert h.chip.stats["REF"] - start_ref >= 3, "refresh starved under load"


def test_sdram_ctrl_sim(tmp_path):
    """Run the golden SDRAM protocol/data checks on RTL or a routed netlist."""
    netlist = os.getenv("SDRAM_CTRL_NETLIST")
    sim = os.getenv("SIM", "verilator")
    if netlist:
        models = Path(os.environ["SKY130_MODELS"])
        sources = [models / "primitives.v", models / "sky130_fd_sc_hd.v", Path(netlist)]
        # Use a short private workspace for the routed netlist and model sources.
        with tempfile.TemporaryDirectory(prefix="sdram-gls-", dir="/tmp") as work:
            build_args = []
            if sim == "icarus":
                build_args = ["-DFUNCTIONAL"]
            elif sim == "verilator":
                build_args = ["-Wno-PINMISSING", "-Wno-TIMESCALEMOD", "-Wno-SPECIFYIGN"]
            run_sim(work, "tb.test_sdram_ctrl", "sdram_ctrl", sources,
                    sim=sim, build_args=build_args, always=True)
    else:
        if sim == "icarus":
            pytest.skip("Icarus RTL build rejects the controller's enum ternary; use Verilator or a routed netlist")
        sources = [Path(ROOT) / "rtl/mem/sdram_ctrl.sv"]
        run_sim(tmp_path, "tb.test_sdram_ctrl", "sdram_ctrl", sources,
                sim=sim, always=True)
