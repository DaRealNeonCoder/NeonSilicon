"""NeonGrid integration tests. Simulate a smaller slice with full-size contexts and buckets."""
import random
import pytest
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb_tools.runner import get_runner

from model.neongrid import attention, fp32, int8_kv
from model.softmax import fp32_mul_ftz
from model.vec_add_fp32 import fp32_add_u32
from neon_mxdot.model.mxdot_model import block_dot, fma_step

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("groups,width", [(1, 1), (3, 2)])
def test_neongrid(tmp_path, groups, width):
    runner = get_runner("verilator")
    top = "gpt_oss_grid_top"
    files = (ROOT / "rtl/top/neongrid.f").read_text().split()
    runner.build(sources=[ROOT / f for f in files], hdl_toplevel=top,
                 build_dir=tmp_path, build_args=["-Wno-TIMESCALEMOD"],
                 parameters=dict(TOKENS=2, ROWS=4, KV=2, GROUP=2, LANES=2, PAGES=16,
                                 GROUPS=groups, WIDTH=width),
                 timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel=top, test_module="tb.test_neongrid")


async def cycle(dut, **signals):
    for name, value in signals.items():
        getattr(dut, name).value = value
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await cycle(dut, rst_n=0, route_valid=0, desc_valid=0, act_write=0, act_pair=0, lookup_stall=0,
                run_valid=0, run_rewind=0, cmd_valid=0, lookup_valid=0, kv_valid=0, attn_valid=0,
                rsp_valid=0, result_ready=0, context_ready=0, router_valid=0, use_router=0)
    await cycle(dut, rst_n=1)


def pack(xs, width=8):
    return sum((x & ((1 << width) - 1)) << (i * width) for i, x in enumerate(xs))


async def wait_for(d, signal, limit=200):
    for _ in range(limit):
        if int(getattr(d, signal).value):
            return
        await cycle(d)
    raise AssertionError(f"Timeout waiting for {signal}")


@cocotb.test()
async def pages_and_reuse(d):
    await reset(d)

    async def command(op, sid, error=False):
        await cycle(d, cmd_valid=1, cmd_op=op, cmd_stream=sid)
        await cycle(d, cmd_valid=0)
        await wait_for(d, "cmd_done")
        assert int(d.done_stream.value) == sid and int(d.cmd_error.value) == error
        return int(d.done_length.value)

    async def lookup(sid, layer, pos, hit=True):
        await cycle(d, lookup_valid=1, lookup_stream=sid, lookup_layer=layer, lookup_pos=pos)
        assert int(d.lookup_done.value) and int(d.lookup_hit.value) == hit
        return int(d.kv_byte_offset.value)

    await command(1, 127, True)
    await command(0, 127)
    await command(0, 127, True)
    for n in range(1, 129):
        assert await command(1, 127) == n
    sliding = await lookup(127, 0, 0)
    full = await lookup(127, 1, 0)
    assert await command(1, 127) == 129
    await lookup(127, 0, 0, False)
    assert await lookup(127, 0, 128) == sliding
    assert await lookup(127, 1, 0) == full
    assert await lookup(127, 3, 0) == full + 16 * 1024
    await lookup(127, 23, 129, False)
    await lookup(127, 24, 1, False)
    await command(0, 2)
    for n in range(1, 113):
        assert await command(1, 2) == n
    other = await lookup(2, 1, 0)
    assert other != full
    assert await command(1, 2, True) == 112  # 16-page pool exhausted
    await command(2, 127)
    await lookup(127, 1, 0, False)
    assert await command(1, 2) == 113
    assert await lookup(2, 1, 0) == other
    await command(0, 127)
    await lookup(127, 1, 0, False)


@cocotb.test()
async def quant_and_attention(d):
    await reset(d)
    rng = random.Random(171)
    samples = [-32768, 32767, -4, 4, 0, -1023, 1020] + [rng.randrange(-1500, 1500) for _ in range(249)]
    await cycle(d, kv_in=pack(samples, 16))
    assert int(d.kv_out.value) == pack(map(int8_kv, samples))

    def heads(n):
        return [[rng.randrange(-128, 128) for _ in range(64)] for _ in range(n)]

    for sid, length in [(119, 5), (0, 1)]:
        q = heads(4)
        sinks = list(map(fp32, [-0.5, 2.0, 0.0, 1.25]))
        keys = [heads(2) for _ in range(length)]
        values = [heads(2) for _ in range(length)]
        expected = attention(q, keys, values, sinks)
        await wait_for(d, "attn_ready")
        await cycle(d, attn_valid=1, attn_stream=sid, context_len=length,
                    query=pack(sum(q, [])), sinks=pack(sinks, 32))
        await cycle(d, attn_valid=0)
        for k, v in zip(keys, values):
            for ch in rng.sample([0, 1], 2):
                await wait_for(d, "kv_ready")
                assert int(d.kv_ready.value) & (1 << ch)
                await cycle(d, kv_valid=1 << ch, keys=pack(sum(k, [])), values=pack(sum(v, [])))
            await cycle(d, kv_valid=0)
        await wait_for(d, "context_valid")
        for chunk in range(8):
            want = pack([x for row in expected for x in row[8*chunk:8*chunk+8]], 16)
            await cycle(d, context_ready=0)
            assert int(d.context_chunk.value) == chunk and int(d.context_stream.value) == sid
            assert int(d.context_data.value) == want, f"chunk {chunk}"
            await cycle(d, context_ready=1)
        await cycle(d, context_ready=0)


@cocotb.test()
async def routed_gemm(d):
    """Route three streams through four experts, two K blocks and a tail group."""
    await reset(d)
    rng = random.Random(415)
    groups = len(d.result) // (8 * 32)
    width = len(d.sum_value) // 32
    streams = [127, 3, 61]
    ids = [31, 4, 1, 8]
    probs = [fp32(x) for x in (0.5, 0.25, 0.1875, 0.0625)]
    acts = {}
    await cycle(d, router_clear=1)
    for e in range(32):
        await cycle(d, router_clear=0, router_valid=1, router_id=e,
                    router_logit=fp32(4-ids.index(e) if e in ids else -1))
    assert int(d.top_ids.value) == pack(ids, 5)
    for stream in streams:
        for b in range(2):
            x = [rng.randrange(-128, 128) for _ in range(32)]
            dx = fp32(rng.random() / 128)
            acts[stream, b] = x, dx
            if groups == 1:
                await cycle(d, router_valid=0, act_write=1, act_bank=1, act_stream=stream,
                            act_block=b, act_xq=pack(x), act_dx=dx, route_valid=0)
        if groups == 3:
            lo, hi = acts[stream, 0], acts[stream, 1]
            await cycle(d, router_valid=0, act_write=1, act_bank=1, act_stream=stream,
                        act_block=0, act_pair=1, act_xq=pack(lo[0]), act_dx=lo[1],
                        act_xq_hi=pack(hi[0]), act_dx_hi=hi[1], route_valid=0)
        await cycle(d, act_write=0, route_valid=1, route_last=stream == streams[-1],
                    route_stream=stream, use_router=1, route_prob=pack(probs, 32))
    await cycle(d, route_valid=0)
    sums = {}
    weights = {}
    for e in ids:
        weights[e] = [[(rng.randbytes(16), rng.randrange(118, 130)) for _ in range(4*groups)]
                      for _ in range(2)]

    async def memory():
        for e in sorted(ids):
            base = (1 << 37) + e * 1024
            d.desc_blocks.value = 2
            await Timer(1, unit="ns")
            await wait_for(d, "desc_ready")
            await cycle(d, desc_valid=1, desc_base=base, desc_layer=e % 24, req_ready=0)
            d.desc_valid.value = 0
            counts = [0] * 4
            while min(counts) < 2*groups:
                accept = rng.randrange(16)
                for c in range(4):
                    if int(d.req_valid.value) & accept & (1 << c):
                        address = int(d.req_addr.value) >> (c*38) & ((1 << 38)-1)
                        assert address == base + 68*counts[c] + 17*c
                        counts[c] += 1
                await cycle(d, req_ready=accept)
            for beat in range(2 * groups):
                b, g = divmod(beat, groups)
                rows = [int.from_bytes(codes, "little") | scale << 128
                        for codes, scale in weights[e][b][g*4:g*4+4]]
                for channels in [0b0110, 0b1000, 0b0001]:
                    await cycle(d, rsp_valid=channels, rsp_data=pack(rows, 136))
            await cycle(d, rsp_valid=0)

    dma = cocotb.start_soon(memory())
    for e in sorted(ids):
        for start in (0, 2):
            group = streams[start:start+2]
            await wait_for(d, "run_ready")
            assert int(d.expert.value) == e
            assert int(d.group_mask.value) == (1 << len(group))-1
            assert int(d.group_stream.value) % (1 << (7*len(group))) == pack(group, 7)
            expected = []
            writes = []
            for sid in group:
                for r in range(4 * groups):
                    acc, ovf = 0, False
                    for b in range(2):
                        x, dx = acts[sid, b]
                        codes, scale = weights[e][b][r]
                        acc, ovf = fma_step(acc, ovf, dx, scale, block_dot(codes, x))
                    assert not ovf
                    expected.append(acc)
                    addr = sid * 4096 + 192 + r
                    sums[addr] = fp32_add_u32(sums.get(addr, 0),
                                             fp32_mul_ftz(acc, probs[ids.index(e)]))
                    writes.append((addr, sums[addr]))
            await cycle(d, run_valid=1, run_bank=1, run_replay=start == 0,
                        run_release=1, run_dense=0, run_scatter=1, run_channel=192)
            await cycle(d, run_valid=0)
            for start_word in range(0, len(writes), width):
                addr = writes[start_word][0]
                val = pack([v for _, v in writes[start_word:start_word+width]], 32)
                await wait_for(d, "sum_valid")
                assert int(d.sum_addr.value) == addr and int(d.sum_value.value) == val
                await cycle(d)
            await wait_for(d, "result_valid")
            await cycle(d)
            assert int(d.result.value) == pack(expected, 32)
            assert int(d.overflow.value) == 0 and int(d.result_layer.value) == e % 24
            await cycle(d, result_ready=1)
            await cycle(d, result_ready=0)
    await dma
    assert int(d.route_ready.value)


@cocotb.test()
async def continuous_batch(d):
    """Open every stream and reuse pages with no bubbles in command submission."""
    await reset(d)
    commands = [(0, s) for s in range(128)] + [(1, s) for s in range(16)]
    # Interleave retires with new reservations when the pool is full.
    commands += [pair for s in range(16) for pair in ((2, s), (1, s+16))]
    sent = received = 0
    for _ in range(400):
        if sent < len(commands) and int(d.cmd_ready.value):
            op, sid = commands[sent]
            await cycle(d, cmd_valid=1, cmd_op=op, cmd_stream=sid)
            sent += 1
        else:
            await cycle(d, cmd_valid=0)
        if int(d.cmd_done.value):
            op, sid = commands[received]
            assert not int(d.cmd_error.value)
            assert int(d.done_stream.value) == sid and int(d.done_length.value) == (op == 1)
            received += 1
            if received == len(commands):
                break
    assert received == len(commands)
    offsets = set()
    for sid in range(32):
        await cycle(d, cmd_valid=0, lookup_valid=1, lookup_stream=sid, lookup_layer=1, lookup_pos=0)
        assert int(d.lookup_hit.value) == (sid >= 16)
        if sid >= 16:
            offsets.add(int(d.kv_byte_offset.value))
    assert len(offsets) == 16


@cocotb.test()
async def projection_cycles(d):
    """Time actual launch-to-first-result latency, excluding descriptor fill."""
    from cocotb.utils import get_sim_time

    await reset(d)
    groups = len(d.result) // (8 * 32)
    for blocks in (90, 128):
        for b in range(blocks):
            for sid in (0, 1):
                await cycle(d, act_write=1, act_bank=0, act_stream=sid, act_block=b,
                            act_dx=fp32(1 / 64), act_xq=pack([sid + 1] * 32))
        await cycle(d, act_write=0, desc_blocks=blocks, desc_valid=0, req_ready=15)
        await wait_for(d, "desc_ready")
        await cycle(d, desc_valid=1, desc_base=0, desc_layer=7)
        row = int.from_bytes(bytes([0x22]*16 + [127]), "little")
        count = 0
        for _ in range(2 * blocks * groups):
            fire = int(d.req_valid.value)
            await cycle(d, desc_valid=0, rsp_valid=fire, rsp_data=pack([row]*4, 136))
            count += fire == 15
            if count == blocks * groups:
                break
        await cycle(d, rsp_valid=0, run_dense=1, dense_mask=3, dense_stream=128)
        await wait_for(d, "run_ready")
        await cycle(d, run_valid=1, run_bank=0, run_replay=0, run_scatter=0)
        start = get_sim_time(unit="ns")
        await cycle(d, run_valid=0)
        await wait_for(d, "result_valid", 4000)
        elapsed = (get_sim_time(unit="ns") - start) // 10
        d._log.info("PROJECTION K=%d latency=%d cycles groups=%d", blocks * 32, elapsed, groups)
        assert elapsed == 3 * blocks + groups + 4
        expected = [fp32(blocks * 0.5)] * (4*groups) + [fp32(blocks)] * (4*groups)
        assert int(d.result.value) == pack(expected, 32)
        await cycle(d, result_ready=1)
        await cycle(d, result_ready=0)


@cocotb.test()
async def sustained_attention(d):
    """Force all heads to take the longest path, then the shortest path."""
    await reset(d)
    length = 128
    for stride in (1, -1):
        q = [[1] * 64] * 4
        k = [[[stride*(i-63)] * 64] * 2 for i in range(length)]
        v = [[[j-i for j in range(64)]] * 2 for i in range(length)]
        sinks = [fp32(-1 if stride == 1 else 1)] * 4
        expected = attention(q, k, v, sinks)
        await cycle(d, attn_valid=1, context_len=length, attn_stream=12,
                    query=pack(sum(q, [])), sinks=pack(sinks, 32))
        issued = 0
        for cycles in range(1600):
            fire = issued < length and int(d.kv_ready.value)==3
            if fire:
                await cycle(d, attn_valid=0, kv_valid=3,
                            keys=pack(sum(k[issued], [])), values=pack(sum(v[issued], [])))
                issued += 1
            else:
                await cycle(d, attn_valid=0, kv_valid=0)
            if int(d.context_valid.value):
                break
        assert issued == length and int(d.context_valid.value)
        d._log.info("ATTENTION stride=%d first_output=%d cycles", stride, cycles+1)
        assert cycles+1 <= length*(11 if stride==1 else 8)+24
        for chunk in range(8):
            want = pack([x for row in expected for x in row[8*chunk:8*chunk+8]], 16)
            assert int(d.context_data.value) == want
            await cycle(d, context_ready=1)
        await cycle(d, context_ready=0)
