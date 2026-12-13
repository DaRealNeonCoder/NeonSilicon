"""Two DMA readers share a single full-width Grid SRAM stack."""

import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer
from cocotb_tools.runner import get_runner

from model.grid_dma_sram import GridDmaSram


@cocotb.test()
async def shared_stack(dut):
    rng = random.Random(4817)

    async def cycle(*, reset=False, count=0, ready=0, write=None):
        dut.clk.value = 0
        dut.rst_n.value = not reset
        dut.desc_valid.value = bool(count)
        dut.count.value = count
        dut.out_ready.value = ready
        dut.load.value = write is not None
        stripe, bank = write or (0, 0)
        dut.load_stripe.value = stripe
        dut.load_bank.value = bank
        dut.load_data.value = (stripes[stripe] >> (2048 * bank)) & ((1 << 2048) - 1)
        await Timer(5, unit="ns")
        exp = model.step(not reset, bool(count), count, ready, write is not None)
        if not reset:
            assert not dut.mismatch.value and not dut.fault.value
            for name in ("desc_ready", "req_valid", "grant", "rsp_valid", "out_valid", "done"):
                assert int(getattr(dut, name).value) == getattr(exp, name), name
            assert int(dut.read_valid.value) == (exp.req_valid == 3)
            assert bool(dut.read_valid.value and dut.read_ready.value) == (exp.grant == 3)
            if exp.req_valid:
                assert int(dut.req_addr.value) == exp.req_addr
            if exp.rsp_valid:
                assert int(dut.rsp_data.value) == exp.rsp_data
            for i, signal in enumerate((dut.data0, dut.data1)):
                if exp.out_valid & (1 << i):
                    assert int(signal.value) == exp.out_data[i], i
                    assert dut.out_last.value[i] == ((exp.out_last >> i) & 1)
        dut.clk.value = 1
        await Timer(5, unit="ns")
        return exp

    # Replace every bank after each abort, so stale data cannot match by chance.
    for attempt in range(3):
        stripes = [rng.getrandbits(34816) for _ in range(8)]
        model = GridDmaSram(stripes)
        await cycle(reset=True)
        for stripe in range(8):
            for bank in range(17):
                await cycle(write=(stripe, bank))
        if attempt == 2:
            break
        await cycle(count=8 if attempt == 0 else 1)
        assert (await cycle()).grant == 3
        assert dut.rsp_valid.value
        if attempt == 1:
            await cycle()
            assert (await cycle(ready=1)).out_valid == 3
            assert int(dut.out_valid.value) == 2 and not dut.rsp_valid.value

    for count in range(1, 9):
        assert (await cycle(count=count)).desc_ready == 3
        completed = 0
        issued = 0
        consumed = [0, 0]
        for age in range(128):
            ready = rng.randrange(4)
            write = (0, 0) if rng.random() < 0.2 else None
            if count == 8 and age < 12:
                # Hold off reader 1 until all four credits are spent.
                ready = 1
                write = (0, 0) if age < 2 else None
            exp = await cycle(ready=ready, write=write)
            if count == 8 and 6 <= age < 12:
                assert exp.req_valid == 1 and exp.grant == 0 and issued == 4
            issued += int(exp.grant == 3)
            for lane in range(2):
                consumed[lane] += (exp.out_valid & ready) >> lane & 1
            assert not completed & exp.done
            completed |= exp.done
            if completed == 3:
                break
        assert completed == 3 and issued == count and consumed == [count, count]
    assert (await cycle()).done == 0


def test_grid_dma_sram(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sources = [root / "rtl/mem" / f"{name}.sv" for name in
               ("weight_dma_burst", "grid_multicast", "grid_weight_sram")]
    sim = os.getenv("SIM", "verilator")
    runner = get_runner(sim)
    runner.build(
        sources=[*sources, root / "tb/grid_dma_sram_tb.sv"],
        hdl_toplevel="grid_dma_sram_tb", build_dir=tmp_path, timescale=("1ns", "1ps"),
        build_args=["-Wno-TIMESCALEMOD"] if sim == "verilator" else [],
    )
    runner.test(hdl_toplevel="grid_dma_sram_tb", test_module="tb.test_grid_dma_sram")
