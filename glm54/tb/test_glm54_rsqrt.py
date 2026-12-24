"""Shared Newton engine, all seed bins, exponent parity and special values."""
from pathlib import Path
import os
import random

import cocotb
from cocotb.triggers import Timer
from model.rmsnorm import rsqrt_lut_nr_step


@cocotb.test()
async def verify(dut):
    async def tick():
        await Timer(1,unit="ns")
        dut.clk.value = 1
        await Timer(1,unit="ns")
        dut.clk.value = 0
        await Timer(1,unit="ns")

    rng = random.Random(5424)
    dut.clk.value = 0
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.x.value = 0
    await tick()
    dut.rst_n.value = 1
    samples = [0, 1, 0x807fffff, 0x7f800000, 0xff800000, 0x7fc00001, 0xbf800000]
    samples += [(e<<23) | (bin_id<<16) | rng.getrandbits(16)
                for e in (1,254) for bin_id in range(128)]
    samples += [(e<<23) | rng.getrandbits(23) for e in range(1,255)]
    samples += [0x3f800000, 0x40000000, 0x7f7fffff]
    for x in samples:
        assert int(dut.in_ready.value)
        dut.in_valid.value = 1
        dut.x.value = x
        await tick()
        dut.in_valid.value = 0
        dut.x.value = 0
        cycles = 1 if x >> 31 or (x>>23)&255 in (0,255) else 38
        for _ in range(cycles-1):
            assert not int(dut.out_valid.value) and not int(dut.in_ready.value)
            await tick()
        assert int(dut.out_valid.value)
        assert int(dut.inv.value) == rsqrt_lut_nr_step(x), hex(x)
    await tick()


def test_rsqrt(tmp_path):
    from tb.grid_sim import run_sim
    vec = Path(__file__).resolve().parents[1]/"rtl/vec"
    run_sim(tmp_path,"glm54.tb.test_glm54_rsqrt","glm54_rsqrt",
            sim=os.getenv("SIM","verilator"), timescale=("1ns","1ps"), always=True,
            sources=[vec/"glm54_mul25.sv",vec/"glm54_rsqrt.sv"])
