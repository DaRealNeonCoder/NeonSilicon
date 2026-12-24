import os
import random
import struct
from pathlib import Path

import cocotb
from cocotb.triggers import Timer
import pytest

from glm54.model.act_quant_mxfp8 import LEVELS, quantize
from glm54.model.e4m3_mul import product


@cocotb.test()
async def check(dut):
    if hasattr(dut, "lanes"):
        for words in blocks():
            dut.lanes.value = sum(x << (32*i) for i, x in enumerate(words))
            await Timer(1, unit="ns")
            assert int(dut.block_o.value) == quantize(words).pack(), words
    else:
        for a in range(256):
            dut.a.value = a
            for b in range(256):
                dut.b.value = b
                await Timer(1, unit="ns")
                want = product(a, b)
                mant = int(dut.mant.value)
                sign = int(dut.sign.value)
                e = dut.exponent.value.to_signed()
                assert int(dut.nan.value) == (want is None)
                if want is None:
                    assert (sign, mant, e) == (0, 0, 0)
                else:
                    assert (sign, mant << (18+e)) == want, (a, b)


def blocks():
    rng = random.Random(54)
    for x in (0, 1, 0x80000000, 0x007fffff, 0x7f7fffff, 0x7f800000, 0xffc00001):
        yield [0]*31 + [x]
    for a, b in zip(LEVELS, LEVELS[1:]):
        mid = int.from_bytes(struct.pack(">f", (a+b)/2), "big")
        yield [0x43e00000] + [mid-1, mid, mid+1, mid | (1 << 31)]*7 + [0]*3
    for e in range(255):
        if e < 12:
            yield [rng.getrandbits(23) for _ in range(31)] + [e << 23]
        yield [(rng.randrange(max(0, e-17), e+1) << 23) | rng.getrandbits(23)
               for _ in range(31)] + [e << 23]
    for _ in range(1000):
        yield [rng.getrandbits(32) for _ in range(32)]


@pytest.mark.parametrize("top", ["e4m3_mul", "act_quant_mxfp8"])
def test_rtl(top, tmp_path):
    from tb.grid_sim import run_sim

    src = Path(__file__).resolve().parents[1] / "rtl" / "mx" / (top+".sv")
    run_sim(tmp_path, "glm54.tb.test_glm54_mx", top, sim=os.getenv("SIM", "verilator"),
            sources=[src], parameters={}, timescale=("1ns", "1ps"), always=True, extra_env={})
