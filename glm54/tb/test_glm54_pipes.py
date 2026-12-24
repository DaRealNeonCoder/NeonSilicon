import os
import random
from pathlib import Path

import cocotb
from cocotb.triggers import Timer
import pytest

from glm54.model.act_quant_mxfp8 import quantize
from glm54.model.mxdot_dual_row import dot
from glm54.tb.test_glm54_mx import blocks


def dots():
    rng = random.Random(5401)
    for fp8 in (0, 1):
        for code in (0, 1, 126, 254, 127, 255):
            a = int.from_bytes(bytes([code])*32, "little")
            for w in ((1, 126, 254, 255) if fp8 else (0x11, 0x77, 0xff)):
                b = int.from_bytes(bytes([w])*32, "little")
                yield fp8, a, b
                yield fp8, a | (254 << 256), b | (254 << 256)
        yield fp8, 255 << 256, 0
        yield fp8, 0, 255 << 256
    for i in range(2048):
        yield i % 2, rng.getrandbits(264), rng.getrandbits(264)


@cocotb.test()
async def stream(dut):
    rng = random.Random(42)
    quant = hasattr(dut, "lanes")
    depth = 12 if quant else 16
    items = list(blocks() if quant else dots())
    expected = {}
    dut.clk.value = 0
    for cycle in range(len(items) + depth + 1):
        reset = cycle in (0, 101, 102)
        active = 1 <= cycle <= len(items) and (cycle <= 400 or rng.randrange(5))
        dut.rst.value = reset
        dut.valid_i.value = bool(active)
        item = items[(cycle-1) % len(items)]
        if quant:
            dut.lanes.value = sum(x << (32*i) for i, x in enumerate(item))
            want = quantize(item).pack()
        else:
            mode, a, b = item
            dut.fp8_i.value = mode
            dut.act_i.value = a
            dut.weight_i.value = b
            want = dot(a, b, mode)
        if reset:
            expected.clear()
        elif active:
            expected[cycle+depth-1] = want
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")
        assert int(dut.valid_o.value) == (cycle in expected), cycle
        if cycle in expected:
            result = expected.pop(cycle)
            if quant:
                assert int(dut.block_o.value) == result, cycle
            else:
                assert int(dut.nan_o.value) == (result is None), cycle
                if result is not None:
                    assert (dut.sum_o.value.to_signed(), dut.exp_o.value.to_signed()) == result, cycle
        dut.clk.value = 0
    await Timer(1, unit="ns")
    assert not expected


@pytest.mark.parametrize("top", ["act_quant_mxfp8_pipe", "mxdot_dual_row"])
def test_pipe(top, tmp_path):
    from tb.grid_sim import run_sim

    root = Path(__file__).resolve().parents[2]
    mx = root / "glm54/rtl/mx"
    sources = [mx / (top+".sv")]
    if top == "mxdot_dual_row":
        sources = [root / "rtl/mx/e2m1_mul.sv", mx / "e4m3_mul.sv"] + sources
    run_sim(tmp_path, "glm54.tb.test_glm54_pipes", top, sim=os.getenv("SIM", "verilator"),
            sources=sources, parameters={}, timescale=("1ns", "1ps"), always=True, extra_env={})
