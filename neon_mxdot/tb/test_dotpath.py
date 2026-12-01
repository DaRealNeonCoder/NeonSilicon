"""V2b: mxdot_dotpath (activation buffer + lanes + block sum).

Loads 32 activations, then streams 1..7 rows of 16 code bytes against the same activations
(the rotating buffer must come back to its start after every row), with random idle cycles,
and checks the dot after each row's 16th byte against the golden model.
"""
from __future__ import annotations

import cocotb
from cocotb.triggers import FallingEdge, Timer

from common import env_int, make_rng, sval, start_clock
from mxdot_model import block_dot


async def idle(dut, rng, p: float) -> None:
    while rng.random() < p:
        dut.load.value = 0
        dut.code_en.value = 0
        dut.byte_in.value = rng.getrandbits(8)   # garbage while idle must be ignored
        await FallingEdge(dut.clk)


async def one_block(dut, rng, xq, rows: list[bytes], p_idle: float) -> None:
    for b in xq:
        await idle(dut, rng, p_idle)
        dut.load.value = 1
        dut.code_en.value = 0
        dut.byte_in.value = b & 0xFF
        await FallingEdge(dut.clk)
    for codes in rows:
        for j in range(16):
            await idle(dut, rng, p_idle)
            dut.load.value = 0
            dut.code_en.value = 1
            dut.first.value = int(j == 0)
            dut.byte_in.value = codes[j]
            if j == 15:
                await Timer(1, "ns")
                got, want = sval(dut.dot_next), block_dot(codes, list(xq))
                assert got == want, f"dot {got} != {want} (xq={xq}, codes={codes.hex()})"
            await FallingEdge(dut.clk)
    dut.code_en.value = 0


@cocotb.test()
async def dotpath_directed_and_random(dut):
    rng = make_rng(dut, "dotpath")
    start_clock(dut.clk)
    dut.load.value = 0
    dut.code_en.value = 0
    dut.first.value = 0
    dut.byte_in.value = 0
    await FallingEdge(dut.clk)

    directed = [
        ([-128] * 32, [bytes([0x77] * 16)]),          # most negative: -49152
        ([-128] * 32, [bytes([0xFF] * 16)]),          # most positive: +49152
        ([127] * 32, [bytes([0x77] * 16), bytes([0xFF] * 16)]),
        ([(-1) ** i * (i + 1) for i in range(32)], [bytes(range(16)), bytes(range(16, 32))]),
        ([0] * 32, [bytes([0x5A] * 16)]),
        (list(range(-16, 16)), [bytes([0x88] * 16), bytes([0x08] * 16)]),   # negative zero codes
    ]
    for xq, rows in directed:
        await one_block(dut, rng, xq, rows, 0.0)

    n = env_int("DOT_BLOCKS", 3000)
    for _ in range(n):
        xq = [rng.randint(-128, 127) for _ in range(32)]
        rows = [bytes(rng.getrandbits(8) for _ in range(16)) for _ in range(rng.randint(1, 7))]
        await one_block(dut, rng, xq, rows, 0.2 if rng.random() < 0.3 else 0.0)
    dut._log.info("dotpath: %d directed + %d random blocks passed", len(directed), n)
