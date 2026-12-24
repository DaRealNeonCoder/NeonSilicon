import os
import random
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

from glm54.model.dsa_lightning_indexer import block_score


@cocotb.test()
async def conversion(dut):
    rng = random.Random(5403)
    numbers = [0, 1, -1, 3, -3, (1 << 24)-1, (1 << 25)-1, -(1 << 41), (1 << 41)-1]
    cases = [(v, e) for v in numbers for e in range(-272, 237)]
    cases.extend((rng.randrange(-(1 << 41), 1 << 41), rng.randint(-272, 236))
                 for _ in range(1000))
    cases.append(None)
    dut.clk.value = 0
    for i, pair in enumerate(cases + [None]*5):
        v, e = pair or (0, 0)
        dut.sum_i.value = v
        dut.exp_i.value = e
        dut.nan_i.value = int(pair is None)
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")
        if i >= 5:
            assert int(dut.y.value) == block_score(cases[i-5]), cases[i-5]
        dut.clk.value = 0
    await Timer(1, unit="ns")


def test_conversion(tmp_path):
    from tb.grid_sim import run_sim
    run_sim(tmp_path, "glm54.tb.test_dsa_dot_fp32", "dsa_dot_fp32",
            sim=os.getenv("SIM", "verilator"), timescale=("1ns", "1ps"), always=True,
            sources=[Path(__file__).resolve().parents[1]/"rtl/attn/dsa_dot_fp32.sv"])
