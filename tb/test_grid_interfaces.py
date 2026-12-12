"""Exercise the deployment interfaces and exact interleaved feedback independently."""
from pathlib import Path
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb_tools.runner import get_runner
import pytest

from neon_mxdot.model.mxdot_model import fma_step, f32_bits


async def step(d, **drive):
    for key, value in drive.items():
        getattr(d, key).value = value
    await RisingEdge(d.clk)
    await Timer(1, unit="ns")


async def check_acc(d, rng):
    for trial in range(50):
        await step(d, clear=1, valid=0)
        sums = [(0, False)]*3
        history = [sums.copy() for _ in range(4)]
        for i in range(3*32+4):
            g = i % 3
            dot = rng.randint(-49152, 49152)
            e = rng.randrange(60, 175)
            dx = f32_bits(rng.uniform(-1, 1))
            if trial % 3 == 0:
                dx = rng.getrandbits(32)
                e = rng.randrange(256)
            if i < 6:
                dot = [49152, 1, -1][g] * (1 if i < 3 else -1)
                e, dx = 127, f32_bits(1)
            valid = i < 96 and (i < 6 or rng.random() < .92)
            if valid:
                sums[g] = fma_step(*sums[g], dx, e, dot)
            history.append(sums.copy())
            await step(d, clear=0, valid=int(valid), dot=dot, e=e, dx=dx, group_id=g)
            want = history.pop(0)
            assert int(d.sums.value) == sum(a << (32*j) for j, (a, _) in enumerate(want))
            assert int(d.flags.value) == sum(int(f) << j for j, (_, f) in enumerate(want))


async def check_reads(d, rng):
    ports = len(d.arvalid)
    width = len(d.rdata) // ports
    beats = 2048 // width
    await step(d, req_valid=0, rvalid=0, arready=0, rresp=0)
    for stripe in (0, 1, 6000000):
        sent = 0
        for _ in range(60):
            ready = rng.getrandbits(ports)
            d.req_addr.value = stripe*17408 + 3*4352
            d.req_valid.value = 1
            d.arready.value = ready
            await Timer(1, unit="ns")
            assert int(d.araddr.value) == stripe * 256
            assert int(d.arlen.value) == beats-1
            assert int(d.arsize.value) == (width//8).bit_length()-1
            assert int(d.arvalid.value) == (1 << ports)-1-sent
            sent |= ready
            done = int(d.req_ready.value)
            await step(d)
            if done:
                break
        assert sent == (1 << ports)-1
        data = [rng.getrandbits(2048) for _ in range(ports)]
        ptr = [0]*ports
        for _ in range(120):
            valid = rng.getrandbits(ports) & int(d.rready.value)
            last = sum((pos == beats-1) << j for j, pos in enumerate(ptr))
            word = sum(((data[j] >> (width*pos)) & ((1 << width)-1)) << (width*j)
                       for j, pos in enumerate(ptr))
            await step(d, req_valid=0, rvalid=valid, rlast=last, rdata=word)
            ptr = [pos + ((valid >> j) & 1) for j, pos in enumerate(ptr)]
            assert int(d.rsp_valid.value) == (min(ptr) == beats)
            if min(ptr) == beats:
                break
        assert int(d.rsp_data.value) == sum(x << (2048*i) for i, x in enumerate(data))
        await step(d, rvalid=0)
        assert not int(d.fault.value)
    await step(d, rvalid=1, rlast=1, rresp=2)
    assert int(d.fault.value)


async def check_commands(d):
    await step(d, cmd_ready=0, desc_ready=0, run_ready=0, host_valid=0)
    words = [5, (1<<126) | (90<<38) | 17408, (2<<126) | 0b101110, 3<<126]
    for word in words * 8:
        assert int(d.host_ready.value)
        await step(d, host_valid=1, host_data=word)
    assert not int(d.host_ready.value)
    for _ in range(8):
        assert int(d.cmd_valid.value) and int(d.cmd_stream.value)==5
        await step(d, host_valid=0, cmd_ready=1, desc_ready=1, run_ready=1)
        assert int(d.desc_valid.value) and int(d.desc_blocks.value)==90
        assert int(d.desc_base.value)==17408
        await step(d)
        assert int(d.run_valid.value) and int(d.run_rewind.value)
        await step(d)
        assert int(d.invalid_cmd.value)
        await step(d)
    assert int(d.host_ready.value) and not int(d.cmd_valid.value)


@cocotb.test()
async def exercise(d):
    cocotb.start_soon(Clock(d.clk, 10, unit="ns").start())
    await step(d, rst_n=0)
    d.rst_n.value = 1
    rng = random.Random(107)
    if hasattr(d, "mismatch"):
        await step(d, valid=1, addr=17, req_ready=1)
        assert not int(d.ready.value)
        await step(d, valid=3, addr=17 | (17 << 38), req_ready=0)
        assert int(d.req_valid.value) and not int(d.ready.value)
        await step(d, req_ready=1)
        assert int(d.ready.value) == 3 and int(d.req_addr.value) == 17
        await step(d, addr=42)
        assert int(d.mismatch.value) and not int(d.ready.value)
        await step(d, addr=0)
        assert int(d.mismatch.value) and not int(d.req_valid.value)
    elif hasattr(d, "dot"):
        await check_acc(d, rng)
    elif hasattr(d, "arvalid"):
        await check_reads(d, rng)
    else:
        await check_commands(d)


@pytest.mark.parametrize("source,params", [
    ("mx/grid_acc", {}), ("ctrl/grid_commands", {}),
    ("mem/grid_axi_read", {"DATA_W": 256}), ("mem/grid_axi_read", {"DATA_W": 512}),
    ("mem/grid_multicast", {}),
], ids=["acc", "commands", "axi256", "axi512", "multicast"])
def test_interfaces(tmp_path, source, params):
    runner = get_runner("icarus")
    top = Path(source).name
    runner.build(sources=[Path(__file__).resolve().parents[1] / "rtl" / (source + ".sv")],
                 hdl_toplevel=top, parameters=params, build_dir=tmp_path,
                 timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel=top, test_module="tb.test_grid_interfaces")
