"""Bank order, single-cycle issue, cache translation and stalled GQA reads."""
from pathlib import Path
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb_tools.runner import get_runner

from model.neongrid import int8_kv


async def tick(d, **inputs):
    for key, value in inputs.items():
        getattr(d, key).value = value
    await RisingEdge(d.clk)
    await Timer(1, unit="ns")


async def reset(d):
    cocotb.start_soon(Clock(d.clk, 10, unit="ns").start())
    await tick(d, rst_n=0, load=0, req_valid=0, lookup_valid=0, cmd_valid=0, ready=0)
    await tick(d, rst_n=1)


@cocotb.test()
async def weight_bank_stream(d):
    await reset(d)
    rng = random.Random(734)
    stripes = [rng.getrandbits(34816) for _ in range(5)]
    for i, data in enumerate(stripes):
        for p in range(17):
            await tick(d, load=1, load_stripe=i, load_bank=p,
                       load_data=(data >> (2048*p)) & ((1 << 2048)-1))
            assert not d.req_ready.value
    for i in [4, 0, 2, 2, 1, 3]:
        await tick(d, load=0, req_valid=1, req_addr=i*17408 + 2*4352)
        assert d.req_ready.value and d.rsp_valid.value
        assert int(d.rsp_data.value) == stripes[i]
    await tick(d, req_valid=0)
    assert not d.rsp_valid.value and not d.fault.value
    for bad in (0, 2*4352 + 1, 5*17408 + 2*4352):
        await tick(d, rst_n=0, req_valid=0)
        await tick(d, rst_n=1, req_valid=1, req_addr=bad)
        assert d.fault.value and not d.rsp_valid.value
        await tick(d, req_addr=2*4352)
        assert d.fault.value and not d.req_ready.value


@cocotb.test()
async def kv_banks_and_stall(d):
    await reset(d)
    rng = random.Random(809)
    for stream in (2, 127):
        for op in (0, 1, 1):
            await tick(d, cmd_valid=1, cmd_op=op, cmd_stream=stream)
            await tick(d, cmd_valid=0)
            assert d.cmd_done.value and not d.cmd_error.value
    vectors = []
    for stream, layer, pos in [(2, 1, 0), (2, 1, 1), (127, 23, 1), (127, 0, 0)]:
        x = [rng.randint(-1500, 1500) for _ in range(1024)]
        data = sum((a & 65535) << (16*i) for i, a in enumerate(x))
        expected = int.from_bytes(bytes(int8_kv(a) & 255 for a in x), "little")
        request = dict(lookup_stream=stream, lookup_layer=layer, lookup_pos=pos)
        await tick(d, lookup_valid=1, store=1, kv_in=data, **request)
        assert d.lookup_hit.value
        vectors.append((request, expected))
    await tick(d, lookup_valid=0)

    def check(idx):
        assert int(d.valid.value) == 255 << (8*idx)
        assert (int(d.values.value) << 4096 | int(d.keys.value)) == vectors[idx][1]

    # Two reads in flight. The third must wait for the first destination.
    await tick(d, lookup_valid=1, store=0, engine=0, **vectors[0][0])
    await tick(d, engine=1, **vectors[1][0])
    for _ in range(4):
        check(0)
        assert d.lookup_stall.value
        await tick(d, engine=2, **vectors[2][0])
    await tick(d, ready=255)
    check(1)
    await tick(d, ready=255 << 8, engine=3, **vectors[3][0])
    check(2)
    await tick(d, ready=255 << 16, lookup_valid=0)
    check(3)
    await tick(d, ready=255 << 24, lookup_valid=1, lookup_stream=2, lookup_layer=1,
               lookup_pos=2, store=0)
    assert not d.lookup_hit.value
    await tick(d, lookup_valid=0)
    assert int(d.valid.value) == 0


def test_sram(tmp_path):
    root = Path(__file__).resolve().parents[1]
    runner = get_runner("verilator")
    sources = ["rtl/mem/grid_weight_sram.sv", "rtl/mem/grid_kv_sram.sv",
               "rtl/attn/kv_quant_int8.sv", "rtl/attn/paged_kv_ctrl.sv", "tb/grid_sram_tb.sv"]
    runner.build(sources=[root / f for f in sources], hdl_toplevel="grid_sram_tb",
                 build_dir=tmp_path, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="grid_sram_tb", test_module="tb.test_grid_sram")
