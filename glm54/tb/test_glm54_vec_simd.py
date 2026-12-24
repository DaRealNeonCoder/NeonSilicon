from collections import deque
import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer

from model.rmsnorm import f32_to_u32, rsqrt_lut_nr_step
from glm54.model.glm54_vec_simd import Op, pack, vector
from glm54.model.mxdot_dual_row import dot


@cocotb.test()
async def mixed_vectors(dut):
    rng = random.Random(5423)
    lanes = len(dut.a_i)//32
    overlap = hasattr(dut,"tile_valid")
    tile_results = {}
    overlapped = 0
    async def tick():
        await Timer(1,unit="ns")
        dut.clk.value = 1
        await Timer(1,unit="ns")
        dut.clk.value = 0
        await Timer(1,unit="ns")

    dut.clk.value = 0
    for name in "a_i b_i beta_i phi_i in_valid tag_i last_i op_i out_ready rsqrt_valid mean_sq_eps".split():
        getattr(dut,name).value = 0

    for epoch in range(2):
        dut.rst_n.value = 0
        await tick()
        assert not int(dut.out_valid.value)
        dut.rst_n.value = 1
        dut.in_valid.value = 0
        dut.op_i.value = 7
        x = f32_to_u32(2.125+epoch)
        dut.mean_sq_eps.value = x
        dut.rsqrt_valid.value = 1
        await Timer(1,unit="ns")
        assert int(dut.rsqrt_ready.value) and not int(dut.in_ready.value)
        await tick()
        dut.rsqrt_valid.value = 0
        for _ in range(40):
            if int(dut.rsqrt_done.value):
                break
            await tick()
        inv = rsqrt_lut_nr_step(x)
        assert int(dut.rsqrt_done.value) and int(dut.inv_rms.value) == inv
        pending = deque()
        tile_results.clear()
        stalled = False
        issued = 0
        limit = 32 if epoch == 0 else 150
        ops = list(Op)
        for cycle in range(450):
            ready = epoch == 1 and (cycle < 60 or (cycle > 110 and rng.random() < .8))
            dut.out_ready.value = ready
            if not stalled:
                op = ops[issued%6] if issued < 72 else rng.choice(ops)
                a = [f32_to_u32(rng.uniform(-14,14)) for _ in range(lanes)]
                b = [f32_to_u32(rng.uniform(-4,4)) for _ in range(lanes)]
                if op == Op.QUANT:
                    a[0] = f32_to_u32(512)
                    if issued > 80:
                        a[-1] = 0x7f800000
                if op == Op.SWIGLU and issued > 40:
                    a[:2] = [0x7fc00001,0x80000000]
                phi = [rng.getrandbits(16) for _ in range(lanes//2)]
                beta = f32_to_u32(rng.random())
                last = issued%7 == 6
                tag = (issued*17) % 256
                valid = issued < limit and (issued < 94 or rng.random() < .9)
                dut.in_valid.value = valid
                dut.a_i.value, dut.b_i.value = pack(a),pack(b)
                dut.phi_i.value, dut.beta_i.value = pack(phi,16),beta
                dut.tag_i.value, dut.last_i.value, dut.op_i.value = tag,last,int(op)
            await Timer(1,unit="ns")
            if overlap:
                assert int(dut.tile_ready.value)
                assert int(dut.tile_valid.value) == (3 if cycle in tile_results else 0)
                if cycle in tile_results:
                    for i, result in enumerate(tile_results.pop(cycle)):
                        assert (int(dut.tile_nan.value) >> i) & 1 == (result is None)
                        if result is not None:
                            s,e = result
                            assert (int(dut.tile_sums.value) >> (42*i)) & ((1<<42)-1) == s % (1<<42)
                            assert (int(dut.tile_exps.value) >> (10*i)) & 1023 == e % 1024
            if epoch and cycle < 60:
                assert int(dut.out_valid.value) == (cycle >= 22)
                assert int(dut.in_ready.value)
            if int(dut.out_valid.value):
                expected = pending[0]
                assert (int(dut.op_o.value),int(dut.tag_o.value),int(dut.last_o.value)) == expected[:3]
                assert int(dut.y_o.value) == expected[3], (cycle,expected[:3])
                if ready:
                    pending.popleft()
                    if overlap and expected[0] == Op.QUANT:
                        weights = [(127<<256) | int("22"*16,16),(129<<256) | int("aa"*16,16)]
                        tile_results[cycle+16] = [
                            dot((expected[3] >> (264*i)) & ((1<<264)-1), w, False)
                            for i,w in enumerate(weights)]
                        overlapped += int(valid and int(dut.in_ready.value))
            stalled = valid and not int(dut.in_ready.value)
            if valid and not stalled:
                pending.append((op,tag,last,vector(op,a,b,beta,phi,inv)))
                issued += 1
            assert len(pending) <= 32
            if cycle == 32 and not epoch:
                assert not int(dut.in_ready.value) and len(pending) == 32
                break
            await tick()
            if issued == limit and not pending and not tile_results:
                break
        assert issued == limit
        if epoch:
            assert not pending and not tile_results
    if overlap:
        assert overlapped >= 5
    await Timer(1,unit="ns")


def test_simd(tmp_path):
    from tb.grid_sim import run_sim
    root = Path(__file__).resolve().parents[2]
    sim = os.getenv("SIM","verilator")
    lanes = int(os.getenv("GLM54_LANES", "64" if sim == "icarus" else "2"))
    sources = [root/"glm54/rtl/mx/act_quant_mxfp8_pipe.sv"]
    sources.extend(sorted((root/"glm54/rtl/vec").glob("*.sv")))
    top, params = "glm54_vec_simd", {"LANES":lanes}
    if lanes == 64:
        top, params = "vec_tile_overlap", {}
        sources.append(root/"rtl/mx/e2m1_mul.sv")
        sources.extend(root/"glm54/rtl/mx"/(f+".sv")
                       for f in ("e4m3_mul","mxdot_dual_row","mxdot_dual_tile"))
        sources.append(root/"glm54/tb/vec_tile_overlap.sv")
    run_sim(tmp_path,"glm54.tb.test_glm54_vec_simd",top,sim=sim,
            sources=sources,parameters=params,timescale=("1ns","1ps"),always=True)
