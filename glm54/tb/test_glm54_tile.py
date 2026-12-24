import os
import random
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

from glm54.model.mxdot_dual_tile import tile


def pack(words, width):
    return sum(w << (width*i) for i, w in enumerate(words))


def signed(word, i, width):
    field = (word >> (width*i)) & ((1 << width)-1)
    sign = 1 << (width-1)
    return (field ^ sign) - sign


@cocotb.test()
async def stationary(dut):
    rng = random.Random(5413)
    rows = len(dut.weights_i) // 272
    tokens = len(dut.mask_i)
    full = (1 << tokens)-1
    pending = {}
    bank = None
    dut.clk.value = 0
    for n in range(86):
        rst = n in (0, 37)
        load = n in (0, 2, 10, 18, 19, 37, 40, 51, 57)
        mode = n in (10, 19, 51) if load else bool(n % 2)
        issue = n < 70 and n not in (7, 31, 55)
        mask = full if n < 21 else n & full
        # Drive fresh bus contents even without load to detect accidental bypass.
        weights = [rng.getrandbits(272) for _ in range(rows)]
        acts = [(rng.getrandbits(264), rng.getrandbits(264)) for _ in range(tokens)]
        if n == 2:
            weights = [(127 << 128) | int("21"*16,16) |
                       (((128+i) << 128 | int("3f"*16,16)) << 136) for i in range(rows)]
        if n == 10:
            weights = [(127 << 256) | int("38"*32,16) for _ in range(rows)]
            weights[0] |= 255 << 256
        dut.rst.value = rst
        dut.load_i.value = load
        dut.fp8_i.value = mode
        dut.weights_i.value = pack(weights, 272)
        dut.acts_i.value = pack([v for pair in acts for v in pair], 264)
        dut.valid_i.value = issue
        dut.mask_i.value = mask
        await Timer(1, unit="ns")
        assert int(dut.ready_o.value) == (bank is not None and not rst)
        if rst:
            bank = None
            pending.clear()
        else:
            if bank is not None and issue:
                pending[n+15] = tile(bank, acts, saved_mode, mask)
            if load:
                bank, saved_mode = weights, mode
        dut.clk.value = 1
        await Timer(1, unit="ns")
        expected = pending.pop(n, {})
        valid = sum(1 << (2*(r*tokens+t)+b) for r,t,b in expected)
        assert int(dut.valid_o.value) == valid, n
        if expected:
            sums = int(dut.sums_o.value)
            exps = int(dut.exps_o.value)
            nan = int(dut.nan_o.value)
            for (r,t,b), result in expected.items():
                i = 2*(r*tokens+t)+b
                assert (nan >> i) & 1 == (result is None), (n,r,t,b)
                if result is not None:
                    assert (signed(sums,i,42), signed(exps,i,10)) == result, (n,r,t,b)
        dut.clk.value = 0
    await Timer(1, unit="ns")
    assert not pending


def test_tile(tmp_path):
    from tb.grid_sim import run_sim

    root = Path(__file__).resolve().parents[2]
    mx = root / "glm54/rtl/mx"
    sources = [root / "rtl/mx/e2m1_mul.sv"] + [
        mx / (name+".sv") for name in ("e4m3_mul", "mxdot_dual_row", "mxdot_dual_tile")]
    sim = os.getenv("SIM", "verilator")
    # Keep the compiled C++ regression small. Icarus runs all 128 dots.
    params = {"ROWS": 1, "TOKENS": 1} if sim == "verilator" else {}
    run_sim(tmp_path, "glm54.tb.test_glm54_tile", "mxdot_dual_tile", sim=sim,
            sources=sources, parameters=params, timescale=("1ns", "1ps"), always=True, extra_env={})
