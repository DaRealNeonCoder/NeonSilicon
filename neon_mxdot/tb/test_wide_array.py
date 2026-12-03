"""cocotb verification of M7 mxdot_wide_array (P=32 lanes x R=16 rows = 512 weights/cycle)."""
from __future__ import annotations

import os
import random
import sys

import cocotb
from cocotb.triggers import FallingEdge

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import make_rng, start_clock, uval  # noqa: E402
from mxdot_model import block_dot, s8  # noqa: E402


def pack_bytes_le(bs: list[int]) -> int:
    v = 0
    for i, b in enumerate(bs):
        v |= (b & 0xFF) << (8 * i)
    return v


def s17(v: int) -> int:
    v &= 0x1FFFF
    return v - 0x20000 if v & 0x10000 else v


@cocotb.test()
async def test_wide_array_512macs_per_cycle(dut):
    """Stream 200 back-to-back 512-weight cycles (102,400 weights) and check bit-exact dots."""
    rows = int(os.environ.get("WIDE_ROWS", "16"))
    start_clock(dut.clk)
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.xq_blk.value = 0
    dut.codes_flat.value = 0
    dut.e_flat.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)

    rng = make_rng(dut, "wide_array")
    expected_q: list[tuple[list[int], list[int]]] = []

    n_cycles = 200
    for cyc in range(n_cycles + 4):
        if cyc < n_cycles:
            if cyc == 0:
                xq_u8 = [0x80] * 32  # -128
                row_codes = [bytes([0x77] * 16) for _ in range(rows)]  # all +6 -> -49152
                row_e = [128] * rows
            elif cyc == 1:
                xq_u8 = [0x80] * 32
                row_codes = [bytes([0xFF] * 16) for _ in range(rows)]  # all -6 -> +49152
                row_e = [255] * rows
            else:
                xq_u8 = [rng.getrandbits(8) for _ in range(32)]
                row_codes = [bytes(rng.getrandbits(8) for _ in range(16)) for _ in range(rows)]
                row_e = [rng.getrandbits(8) for _ in range(rows)]

            xq_s8 = [s8(b) for b in xq_u8]
            want_dots = [block_dot(row_codes[r], xq_s8) for r in range(rows)]
            expected_q.append((want_dots, row_e))

            dut.in_valid.value = 1
            dut.xq_blk.value = pack_bytes_le(xq_u8)
            codes_all = []
            for rc in row_codes:
                codes_all.extend(rc)
            dut.codes_flat.value = pack_bytes_le(codes_all)
            dut.e_flat.value = pack_bytes_le(row_e)
        else:
            dut.in_valid.value = 0

        await FallingEdge(dut.clk)
        if uval(dut.out_valid):
            want_dots, want_e = expected_q.pop(0)
            dots_raw = uval(dut.dots_flat)
            e_raw = uval(dut.e_out_flat)
            for r in range(rows):
                got_dot = s17((dots_raw >> (17 * r)) & 0x1FFFF)
                got_e = (e_raw >> (8 * r)) & 0xFF
                assert got_dot == want_dots[r], f"row {r}: got dot {got_dot}, want {want_dots[r]}"
                assert got_e == want_e[r], f"row {r}: got E {got_e}, want {want_e[r]}"

    assert not expected_q, f"{len(expected_q)} expected outputs never arrived"
