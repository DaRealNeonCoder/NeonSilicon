"""Exercise the elastic gate against the reference and the Mini bundle."""
from collections import deque
from itertools import product
import json
import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer

from glm54.model.loop_gate_unit import gate
from model.vec_add_fp32 import fp32_add_u32

ROOT = Path(__file__).resolve().parents[2]


def mini_cases(directory):
    ranks = [json.loads((directory/f"die_{i:02d}.json").read_text())["rows"]
             for i in range(4, 8)]
    for rows in zip(*ranks, strict=True):
        row = rows[0]
        if "beta" not in row:
            continue
        for i in range(0, len(row["output"]), 8):
            def lane(record, key):
                return int(record[key][i:i+8], 16)

            h = lane(row, "input")
            for key in ("attention_partial", "ffn_partial"):
                part = lane(row, key)
                for other in rows[1:]:
                    part = fp32_add_u32(part, lane(other, key))
                h = fp32_add_u32(h, part)
            yield lane(row, "residual"), h, int(row["beta"], 16), lane(row, "output")


@cocotb.test()
async def verify(dut):
    rng = random.Random(5421)
    edges = (0, 1, 2, 3, 0x7fffff, 0x800000, 0x3f000000, 0x3f400000,
             0x3f800000, 0x3f800001, 0x7f7fffff, 0x7f800000, 0x7fc12345,
             0x80000000, 0x80000001, 0xbf800000, 0xff800000)
    cases = [(x,h,b,gate(x,h,b)) for x,h,b in product(edges, repeat=3)]
    for i in range(5000):
        x, h, b = (rng.getrandbits(32) for _ in range(3))
        if i % 3 == 0:
            x = 0
        cases.append((x,h,b,gate(x,h,b)))
    directory = ROOT / "build/glm54-mini"
    if os.getenv("GLM54_REPLAY_MINI") or (directory/"manifest.json").exists():
        vectors = list(mini_cases(directory))
        assert len(vectors) == 1536
        cases.extend(vectors)
        dut._log.info("Replaying %d Mini lanes", len(vectors))

    pending = deque()
    index = 0
    held = None
    presenting = False
    dut.clk.value = 0
    for cycle in range(4*len(cases)):
        reset = cycle in (0, 37, 38, 182)
        ready = cycle < 24 or (not 24 <= cycle <= 37 and rng.random() < .75)
        if reset:
            # Reissue flushed operands so reset cannot hide a corner case.
            index -= len(pending)
            pending.clear()
            held = None
            presenting = False
        elif not presenting and index < len(cases):
            presenting = cycle < 50 or rng.random() < .85
        x,h,b,want = cases[index] if index < len(cases) else (0,0,0,0)
        last = index % 13 == 12 or index == len(cases)-1
        dut.rst_n.value = not reset
        dut.out_ready.value = ready
        dut.in_valid.value = presenting
        dut.in_last.value = last
        dut.x.value, dut.h.value, dut.beta.value = x,h,b
        await Timer(1, unit="ns")
        valid = int(dut.out_valid.value)
        if reset:
            assert not valid
        if cycle in range(1,24):
            assert valid == (cycle >= 22)
            assert int(dut.in_ready.value)
        if held is not None:
            assert valid
        if valid:
            got = int(dut.y.value), int(dut.out_last.value)
            assert pending and got == pending[0][:2], (cycle, got, pending[0])
            if held is not None:
                assert held == got
            held = None if ready else got
            if ready:
                pending.popleft()
        if presenting and int(dut.in_ready.value):
            pending.append((want,last,hex(x),hex(h),hex(b)))
            index += 1
            presenting = False
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")
        dut.clk.value = 0
        if index == len(cases) and not pending:
            break
    await Timer(1, unit="ns")
    assert index == len(cases) and not pending


def test_loop_gate(tmp_path):
    from tb.grid_sim import run_sim
    run_sim(tmp_path, "glm54.tb.test_loop_gate_unit", "loop_gate_unit",
            sim=os.getenv("SIM", "verilator"), timescale=("1ns", "1ps"), always=True,
            sources=[ROOT/"glm54/rtl/vec/loop_add_pipe.sv", ROOT/"glm54/rtl/vec/loop_gate_unit.sv"])
