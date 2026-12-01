"""V3 (and V6 on a netlist): the whole chip through the Tiny Tapeout pins.

A single falling-edge loop is driver, monitor and protocol checker:
  * input: holds in_valid and the byte until taken; random gaps between bytes
  * output: random out_ready stalls; checks out_valid / out_data stay put while stalled
  * scoreboard: every response byte against mxdot_model.Chip fed the same stream
Set GLS=1 when the DUT is a gate-level netlist (internal signals are then not visible).
"""
from __future__ import annotations

import os
import struct

import cocotb
import numpy as np
from cocotb.triggers import FallingEdge

from common import Coverage, env_int, make_rng, start_clock, uval  # sets sys.path first
import llm_formats as lf  # noqa: E402  (the engine's packers, shaders/ML/tests)
from mxdot_model import (OP_BLOCK, OP_CLEAR, OP_ID, OP_NOP, OP_READ, OP_STATUS, Chip,
                         decode_reads, fma_classify, frame_block, gemv_stream)
from vectors import rand_block

GLS = os.environ.get("GLS", "0") == "1"
CORE_STATES = ["OP", "DX", "XQ", "E", "CODE", "CLEAR", "WAIT", "SEND"]
DATA_STATES = {"OP", "DX", "XQ", "E", "CODE"}


def rows_of(dut) -> int:
    return int(os.environ.get("ROWS", "4"))


async def reset(dut) -> None:
    dut.rst_n.value = 0
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(3):      # two synchronizer flops
        await FallingEdge(dut.clk)


def core_state(dut) -> str | None:
    if GLS:
        return None
    return CORE_STATES[uval(dut.u_core.state)]


async def run_stream(dut, stream: bytes, rng, p_gap=0.0, p_stall=0.0, cov: Coverage | None = None,
                     max_cycles=10_000_000, stats: dict | None = None, wait_idle: bool = True) -> bytes:
    """Send `stream`, collect every response byte, return them once the chip is idle.
    wait_idle=False: for a stream that ends mid-frame, return 20 quiet cycles after the last byte."""
    out = bytearray()
    i = 0
    presenting = False
    prev_in_ready = 0
    prev_out_stalled = None     # (out_data) if out_valid && !out_ready at the previous edge
    idle_edges = 0
    for _ in range(max_cycles):
        await FallingEdge(dut.clk)
        uio = uval(dut.uio_out)
        in_ready, out_valid, busy = (uio >> 1) & 1, (uio >> 2) & 1, (uio >> 7) & 1
        out_data = uval(dut.uo_out)
        assert uval(dut.uio_oe) == 0b1011_0110

        if prev_out_stalled is not None:
            assert out_valid, "out_valid dropped while the host was stalling"
            assert out_data == prev_out_stalled, "out_data changed while the host was stalling"

        # the byte presented at the previous falling edge moved on the rising edge between
        if presenting and prev_in_ready:
            i += 1
            presenting = False
        if not presenting and i < len(stream) and rng.random() >= p_gap:
            presenting = True
        dut.ui_in.value = stream[i] if presenting else rng.getrandbits(8)
        out_ready = int(rng.random() >= p_stall)

        st = core_state(dut)
        if presenting and not in_ready:
            if cov is not None and st is not None:
                cov.hit(("in_stall", st))
            if stats is not None and st in DATA_STATES:
                stats["data_stalls"] = stats.get("data_stalls", 0) + 1
        if out_valid and not out_ready and cov is not None and st is not None:
            cov.hit(("out_stall", st))
        if cov is not None and st == "WAIT":
            cov.hit(("read_wait_busy",))

        dut.uio_in.value = int(presenting) | (out_ready << 3)
        if out_valid and out_ready:
            out.append(out_data)
        prev_out_stalled = out_data if (out_valid and not out_ready) else None
        prev_in_ready = in_ready

        if i >= len(stream) and not presenting and not out_valid and (not busy or not wait_idle):
            idle_edges += 1
            if idle_edges > (3 if wait_idle else 20):
                return bytes(out)
        else:
            idle_edges = 0
    raise AssertionError(f"stream not finished after {max_cycles} cycles ({i}/{len(stream)} bytes)")


def model_with_coverage(rows: int, cov: Coverage | None) -> Chip:
    chip = Chip(rows)
    if cov is None:
        return chip
    orig = chip._block

    def block(p: bytes) -> None:
        dx = struct.unpack("<I", p[0:4])[0]
        from mxdot_model import block_dot, s8
        xq = [s8(b) for b in p[4:36]]
        for r in range(rows):
            o = 36 + 17 * r
            if not chip.ovf[r]:
                c = fma_classify(chip.acc[r], dx, p[o], block_dot(p[o + 1:o + 17], xq))
                cov.hit(("fma_path", c["path"]))
                if "round" in c:
                    cov.hit(("fma_round", c["round"]))
            cov.hit(("row", r))
        orig(p)

    chip._block = block
    return chip


def random_commands(rng, rows: int, n_cmds: int) -> bytes:
    s = bytearray()
    for _ in range(n_cmds):
        k = rng.random()
        if k < 0.55:
            s += frame_block(*rand_block(rng, rows))
        elif k < 0.65:
            s.append(OP_READ)
        elif k < 0.72:
            s.append(OP_CLEAR)
        elif k < 0.80:
            s.append(OP_STATUS)
        elif k < 0.85:
            s.append(OP_ID)
        elif k < 0.92:
            s.append(OP_NOP)
        else:
            s.append(rng.choice([0x06, 0x10, 0x7F, 0x80, 0xFF, rng.randint(6, 255)]))
    s.append(OP_READ)
    s.append(OP_STATUS)
    return bytes(s)


def new_cov(rows: int) -> Coverage:
    cov = Coverage(f"top_r{rows}" + ("_gls" if GLS else ""))
    for op in [OP_NOP, OP_CLEAR, OP_BLOCK, OP_READ, OP_STATUS, OP_ID, "unknown"]:
        cov.require(("op", op))
    for r in range(rows):
        cov.require(("row", r))
    if not GLS:
        for st in ["OP", "DX", "XQ", "E", "CODE", "WAIT", "SEND", "CLEAR"]:
            cov.require(("in_stall", st))
        cov.require(("out_stall", "SEND"), ("read_wait_busy",))
        cov.exclude(("in_stall", "OP"), "in_ready is constant 1 in S_OP")
        cov.exclude(("in_stall", "DX"), "in_ready is constant 1 in S_DX")
        cov.exclude(("in_stall", "XQ"), "in_ready is constant 1 in S_XQ")
        cov.exclude(("in_stall", "E"), "in_ready is constant 1 in S_E")
        cov.exclude(("in_stall", "CODE"),
                    "H3 unreachable: an FMA job ends 15 cycles after accept, the next 16th code byte "
                    "is at least 17 transfers later; covered by the formal in_ready property instead")
    for p in ["add", "sub", "acc_zero", "dot_zero"]:
        cov.require(("fma_path", p))
    for r in ["exact", "down", "up"]:
        cov.require(("fma_round", r))
    return cov


def count_ops(stream: bytes, rows: int, cov: Coverage) -> None:
    i = 0
    n = 37 + 17 * rows
    while i < len(stream):
        op = stream[i]
        if op == OP_BLOCK:
            cov.hit(("op", OP_BLOCK))
            i += n
            continue
        cov.hit(("op", op if op in (OP_NOP, OP_CLEAR, OP_READ, OP_STATUS, OP_ID) else "unknown"))
        i += 1


@cocotb.test()
async def t1_id_status_unknown(dut):
    start_clock(dut.clk)
    await reset(dut)
    rng = make_rng(dut, "t1")
    rows = rows_of(dut)
    got = await run_stream(dut, bytes([OP_ID, OP_STATUS, 0x7E, OP_STATUS, OP_STATUS]), rng)
    assert got == b"MXD1" + bytes([rows]) + b"\x00\x80\x00", got.hex()


@cocotb.test()
async def t2_random_streams(dut):
    start_clock(dut.clk)
    rng = make_rng(dut, "t2")
    rows = rows_of(dut)
    cov = new_cov(rows)
    n_streams = env_int("TOP_STREAMS", 40)
    for s in range(n_streams):
        await reset(dut)
        stream = random_commands(rng, rows, rng.randint(5, 40))
        count_ops(stream, rows, cov)
        want = model_with_coverage(rows, cov).feed(stream)
        p_gap = rng.choice([0.0, 0.0, 0.2, 0.6])
        p_stall = rng.choice([0.0, 0.3, 0.8])
        got = await run_stream(dut, stream, rng, p_gap, p_stall, cov)
        assert got == want, f"stream {s}: response mismatch\n got  {got.hex()}\n want {want.hex()}"
    rep = cov.write()
    dut._log.info("top: %d random streams passed; coverage %d/%d, holes %s",
                  n_streams, rep["hit"], rep["required"], rep["holes"])
    # coverage closure is the full run (COV_STRICT=1, R = 4); shorter runs only report
    if os.environ.get("COV_STRICT", "0") == "1":
        assert not rep["holes"], rep["holes"]


@cocotb.test()
async def t3_full_rate_hazards(dut):
    """H1, H2, H4 at full rate: back-to-back BLOCKs, READ / CLEAR / STATUS right after a BLOCK.
    Also checks the FMA keeps up: no stall in a data state at full rate."""
    start_clock(dut.clk)
    await reset(dut)
    rng = make_rng(dut, "t3")
    rows = rows_of(dut)
    s = bytearray([OP_CLEAR])
    for _ in range(30):
        s += frame_block(*rand_block(rng, rows))
        k = rng.random()
        if k < 0.3:
            s.append(OP_READ)
        elif k < 0.4:
            s.append(OP_CLEAR)
        elif k < 0.5:
            s.append(OP_STATUS)
    s.append(OP_READ)
    want = Chip(rows).feed(bytes(s))
    stats: dict = {}
    got = await run_stream(dut, bytes(s), rng, 0.0, 0.0, None, stats=stats)
    assert got == want
    if not GLS:
        assert stats.get("data_stalls", 0) == 0, f"input stalled {stats['data_stalls']} times in data states"


@cocotb.test()
async def t4_reset_mid_frame(dut):
    start_clock(dut.clk)
    rng = make_rng(dut, "t4")
    rows = rows_of(dut)
    for _ in range(env_int("TOP_RESETS", 10)):
        await reset(dut)
        a = random_commands(rng, rows, 6)
        cut = rng.randint(1, len(a) - 1)
        await run_stream(dut, a[:cut], rng, 0.1, 0.0, wait_idle=False)   # may stop mid-frame
        await reset(dut)
        b = random_commands(rng, rows, 6)
        got = await run_stream(dut, b, rng, 0.1, 0.2)
        assert got == Chip(rows).feed(b)


@cocotb.test()
async def t5_engine_data(dut):
    """gpt-oss-shaped data packed by the engine's own helpers (K = 2880, nb = 90)."""
    start_clock(dut.clk)
    await reset(dut)
    rng = make_rng(dut, "t5")
    rows = rows_of(dut)
    n, k = env_int("ENGINE_N", 2 * rows), env_int("ENGINE_K", 2880)
    g = np.random.default_rng(rng.randrange(1 << 30))
    w = g.normal(0, 0.02, (n, k)).astype(np.float32)
    x = g.normal(0, 1, (1, k)).astype(np.float32)
    codes, meta, _ = lf.pack_mxfp4(w)
    xq, d, s = lf.quantize_act_ref(x)
    stream, groups = gemv_stream(codes, meta, xq[0], d[0].astype(np.float32).view(np.uint32), rows)
    want = Chip(rows).feed(stream)
    got = await run_stream(dut, stream, rng, 0.0, 0.0)
    assert got == want
    xs = np.stack([d, s.astype(np.float32)], axis=-1).astype(np.float32)
    ref = lf.gemv_q_ref("mxfp4", codes, meta, xq, xs, n, k, 32)[0]
    y = np.array(decode_reads(got, n), dtype=np.uint32).view(np.float32)
    rel = float(np.abs(y - ref).max() / np.abs(ref).max())
    dut._log.info("engine data: %d x %d, %d bytes streamed, max |y - gemv_q_ref| / max|ref| = %.2e",
                  n, k, len(stream), rel)
