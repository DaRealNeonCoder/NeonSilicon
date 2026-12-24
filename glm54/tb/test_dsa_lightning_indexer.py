import os
import random
from collections import deque
from pathlib import Path

import cocotb
import pytest
from cocotb.triggers import Timer

from glm54.model.dsa_lightning_indexer import index_score


def pack(blocks):
    return sum(x << (264*i) for i, x in enumerate(blocks))


@cocotb.test()
async def stream(dut):
    rng = random.Random(5432)
    n = len(dut.key_i)//264
    one = (127 << 256) | int("38"*32, 16)
    neg = (127 << 256) | int("b8"*32, 16)

    def vector():
        return [(rng.choice([0, 254, 127, rng.randrange(110, 140)]) << 256)
                | (rng.getrandbits(256) & int("fe"*32, 16)) for _ in range(n)]

    pending = deque()
    active = None
    accepted = 0
    key = None
    dut.clk.value = 0
    for cycle in range(1500):
        reset = cycle in (0, 75)
        blocked = 180 <= cycle < 190
        ready = cycle >= 76 and (cycle < 180 or rng.random() < .7)
        reload = cycle in (1, 76, 80, 81, 82, 83, 84, 85, 180, 190) or (
            cycle > 190 and rng.random() < .2)
        q = [one]*n if cycle < 85 else vector()
        weight = {80: 0x3f808000, 81: 0x3f818000, 82: 0xbf800000,
                  83: 0x7fc00000}.get(cycle, 0x3f800000 if cycle < 190 else rng.getrandbits(32))
        tag = cycle % 256
        if key is None and accepted < 400 and (cycle < 190 or rng.random() < .85):
            key = [one]*n if cycle < 85 else vector()
            if cycle == 78:
                key = [neg, one, neg, one][:n]
            if cycle == 79:
                key[0] = 255 << 256
        addr = 32767 - accepted
        last = accepted % 31 == 30
        dut.rst_n.value = int(not reset)
        dut.pass2_i.value = int(blocked)
        dut.query_valid.value = int(reload)
        dut.query_i.value = pack(q)
        dut.weight_i.value = weight
        dut.tag_i.value = tag
        dut.key_valid.value = int(key is not None)
        dut.key_i.value = pack(key or [])
        dut.key_last.value = int(last)
        dut.addr_i.value = addr
        dut.out_ready.value = int(ready)
        await Timer(1, unit="ns")
        if reset:
            if cycle:
                assert len(pending) == 64
            pending.clear()
            active = key = None
            accepted = 0
        else:
            assert int(dut.query_ready.value) == (not blocked)
            valid = bool(pending and pending[0][0] <= cycle)
            assert int(dut.out_valid.value) == valid, cycle
            if valid:
                got = tuple(int(x.value) for x in (dut.score_o, dut.entry_o, dut.tag_o, dut.out_last))
                assert got == pending[0][1:], (cycle, got, pending[0])
                if ready:
                    pending.popleft()
            can_issue = not blocked and active is not None and len(pending) < 64
            assert int(dut.key_ready.value) == can_issue
            if can_issue and key is not None:
                query, w, t = active
                pending.append((cycle+43, *index_score(query, key, w, addr), t, last))
                accepted += 1
                key = None
            if reload and not blocked:
                active = q, weight, tag
        dut.clk.value = 1
        await Timer(1, unit="ns")
        dut.clk.value = 0
        await Timer(1, unit="ns")
        if accepted == 400 and not pending:
            break
    assert accepted == 400 and not pending


@pytest.mark.parametrize("mini", [0, 1])
def test_indexer(tmp_path, mini):
    from tb.grid_sim import run_sim
    root = Path(__file__).resolve().parents[2]
    files = ["rtl/mx/e2m1_mul", "glm54/rtl/mx/e4m3_mul", "glm54/rtl/mx/mxdot_dual_row",
             "glm54/rtl/vec/loop_add_pipe", "glm54/rtl/vec/glm54_mul25",
             "glm54/rtl/vec/glm54_mul_ftz", "glm54/rtl/attn/dsa_dot_fp32",
             "glm54/rtl/attn/dsa_lightning_indexer"]
    run_sim(tmp_path, "glm54.tb.test_dsa_lightning_indexer", "dsa_lightning_indexer",
            sim=os.getenv("SIM", "verilator"), timescale=("1ns", "1ps"), always=True,
            parameters={"MINI": mini}, sources=[root/(f+".sv") for f in files])
