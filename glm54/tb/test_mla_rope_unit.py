"""Stream full 256-element heads, with consecutive tags and both phase profiles."""
from collections import deque
import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer

from glm54.model.mla_rope_unit import rotate
from glm54.model.glm54_vec_simd import pack


@cocotb.test()
async def stream(dut):
    rng = random.Random(5431)
    width = len(dut.x_i)//32
    dut.clk.value = 0

    async def tick():
        await Timer(1,unit="ns")
        dut.clk.value = 1
        await Timer(1,unit="ns")
        dut.clk.value = 0
        await Timer(1,unit="ns")

    positions = [0,1,4095,32767,32768,65535,524288,733816,1048575]
    requests = []
    for tag in range(64):
        pos = positions[tag//2] if tag//2<len(positions) else rng.getrandbits(20)
        yarn = tag%2
        head = [rng.getrandbits(32) for _ in range(256)]
        if tag<16:
            head[192:200] = [0x3f800000,0,0,0xbf800000,1,0x7f800000,0x7f7fffff,0x7f7fffff]
        expected = rotate(head,pos,yarn)
        for beat in range(4):
            sl = slice(beat*64,beat*64+width)
            requests.append((pos,yarn,tag,beat,pack(head[sl]),pack(expected[sl])))

    for epoch in range(2):
        dut.rst_n.value = 0
        dut.in_valid.value = 0
        dut.out_ready.value = 0
        await tick()
        assert not int(dut.out_valid.value)
        dut.rst_n.value = 1
        index = 0
        pending = deque()
        held = False
        for cycle in range(1000):
            ready = epoch and (cycle < 80 or (cycle > 135 and rng.random()<.7))
            valid = index < len(requests) and (held or cycle < 150 or rng.random()<.9)
            pos,yarn,tag,beat,x,y = requests[index % len(requests)]
            dut.in_valid.value = valid
            dut.position_i.value, dut.yarn_i.value = pos,yarn
            dut.tag_i.value, dut.beat_i.value, dut.x_i.value = tag,beat,x
            dut.out_ready.value = ready
            await Timer(1,unit="ns")
            if epoch and cycle < 80:
                assert int(dut.in_ready.value)
                assert int(dut.out_valid.value) == (cycle>=22)
            if int(dut.out_valid.value):
                assert (int(dut.tag_o.value),int(dut.beat_o.value),int(dut.last_o.value),
                        int(dut.y_o.value)) == pending[0], (cycle,pending[0][:2])
                if ready:
                    pending.popleft()
            held = valid and not int(dut.in_ready.value)
            if valid and not held:
                pending.append((tag,beat,beat==3,y))
                index += 1
            if not epoch and cycle==35:
                assert held and len(pending)==32
                break
            await tick()
            if index == len(requests) and not pending:
                assert not int(dut.out_valid.value)
                break
        if epoch:
            assert index == len(requests) and not pending
    await Timer(1,unit="ns")


def test_mla(tmp_path):
    from tb.grid_sim import run_sim
    rtl = Path(__file__).resolve().parents[1]/"rtl"
    sim = os.getenv("SIM","verilator")
    files = [rtl/"vec"/("glm54_"+n+".sv") for n in ("mul25","rope_pair","rope_sum","vec_queue")]
    files.extend(rtl/"attn"/("mla_"+n+".sv") for n in ("phase_rom","phase","rope_lane","rope_unit"))
    run_sim(tmp_path,"glm54.tb.test_mla_rope_unit","mla_rope_unit",sim=sim,
            sources=files,parameters={"PAIRS":32 if sim=="icarus" else 2},
            timescale=("1ns","1ps"),always=True)
