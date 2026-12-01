"""V2c: mxdot_fma against fma_step, bit-exact, with functional coverage of the FMA paths.

The testbench plays the accumulator file: it drives acc_in / ovf_in for the job's row, applies
the unit's write-backs, and compares the resulting (acc, ovf) with the golden model. It also
checks the latency of every job: the write-back strobe 15 cycles after accept on the arithmetic path.
"""
from __future__ import annotations

import cocotb
from cocotb.triggers import FallingEdge

from common import Coverage, env_int, make_rng, start_clock, uval
from mxdot_model import fma_classify, fma_step
from vectors import fma_job

DIRECTED = [
    # (acc, dx, E, dot): zero / special inputs
    (0x3F800000, 0x3F800000, 128, 0),
    (0x3F800000, 0x00000000, 128, 5),
    (0x3F800000, 0x80000000, 128, 5),
    (0x3F800000, 0x00000001, 128, 5),
    (0x3F800000, 0x7F800000, 128, 5),
    (0x3F800000, 0xFF800000, 128, 5),
    (0x3F800000, 0x7FC00000, 128, 5),
    (0x3F800000, 0x3F800000, 0, 49152),
    (0x3F800000, 0x3F800000, 1, -49152),
    (0x3F800000, 0x3F800000, 255, 1),
    (0x3F800000, 0x7F000000, 255, 1),
    (0x00000000, 0x3F800000, 128, 1),
    (0x00000000, 0x3F800000, 128, -49152),
    # exact cancellation: 1.0 + (-1.0)
    (0x3F800000, 0xBF800000, 128, 1),
    # ties: 1.0 + 2^-24 (even, stays), (1 + 2^-23) + 2^-24 (odd, rounds up)
    (0x3F800000, 0x3F800000, 104, 1),
    (0x3F800001, 0x3F800000, 104, 1),
    # max normal + half an ulp: rounds up into overflow
    (0x7F7FFFFF, 0x3F800000, 231, 1),
    # (1 + 2^-23) * 2^-126 - 2^-126 = 2^-149: below the normal range, flushes to +0
    (0x00800001, 0xBF800000, 2, 1),
]


async def run_job(dut, regs, acc, ovf, dx, e, dot) -> int:
    """Drive one job (row 0), apply write-backs to regs, return the write-back cycle (or -1)."""
    regs[0] = (acc, ovf)
    dut.in_valid.value = 1
    dut.in_dot.value = dot & 0x1FFFF
    dut.in_e.value = e
    dut.in_dx.value = dx
    dut.in_row.value = 0
    dut.acc_in.value = acc
    dut.ovf_in.value = int(ovf)
    assert uval(dut.in_ready) == 1
    await FallingEdge(dut.clk)          # accepted on the rising edge just passed
    dut.in_valid.value = 0
    wr_cycle = -1
    for cyc in range(1, 40):
        if uval(dut.wr_en):
            assert uval(dut.row) == 0
            regs[0] = (uval(dut.wr_acc), bool(uval(dut.wr_ovf)))
            dut.acc_in.value = regs[0][0]
            dut.ovf_in.value = int(regs[0][1])
            wr_cycle = cyc
        if not uval(dut.busy):
            return wr_cycle
        await FallingEdge(dut.clk)
    raise AssertionError("FMA job did not finish within 40 cycles")


@cocotb.test()
async def fma_random_and_directed(dut):
    rng = make_rng(dut, "fma")
    start_clock(dut.clk)
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.acc_in.value = 0
    dut.ovf_in.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)

    cov = Coverage("fma")
    for p in ["dot_zero", "dx_flush", "dx_special", "scale_flush", "scale_ovf", "add", "sub",
              "cancel_zero", "acc_zero", "ovf_in"]:
        cov.require(("path", p))
    for r in ["exact", "down", "up", "tie_even", "tie_odd"]:
        cov.require(("round", r))
    for op in ["add", "sub"]:
        for g in ["0", "1", "2-23", "24-41", "42+"]:
            cov.require(("gap", op, g))
    for res in ["normal", "ovf", "flush"]:
        cov.require(("result", res))
    for lost in ["0", "1", "2-23", "24+"]:
        cov.require(("sub_lost", lost))

    regs = {0: (0, False)}
    n = env_int("FMA_JOBS", 20000)
    jobs = [(a, d, e, t, "directed") for a, d, e, t in DIRECTED]
    jobs += [fma_job(rng) for _ in range(n)]
    for i, (acc, dx, e, dot, kind) in enumerate(jobs):
        ovf = (kind != "directed") and rng.random() < 0.02
        want = fma_step(acc, ovf, dx, e, dot)
        wr_cycle = await run_job(dut, regs, acc, ovf, dx, e, dot)
        got = regs[0]
        assert got == want, (f"job {i} ({kind}): acc={acc:#010x} ovf={ovf} dx={dx:#010x} E={e} dot={dot}: "
                             f"got ({got[0]:#010x}, {got[1]}) want ({want[0]:#010x}, {want[1]})")
        if ovf:
            cov.hit(("path", "ovf_in"))
            continue
        c = fma_classify(acc, dx, e, dot)
        cov.hit(("path", c["path"]))
        if "round" in c:
            cov.hit(("round", c["round"]))
            cov.hit(("result", c["result"]))
            if c["gap"] != "none":
                cov.hit(("gap", c["path"], c["gap"]))
            if c["path"] == "sub":
                lost = c["lost"]
                cov.hit(("sub_lost", "0" if lost == 0 else "1" if lost == 1 else "2-23" if lost <= 23 else "24+"))
            # 14 stages after the accept edge (CHK, 8 x MUL, ORDER, SHIFT, ADD, NORM, ROUND),
            # then the write-back strobe: seen 15 falling edges after accept
            assert wr_cycle == 15, f"job {i}: write-back after {wr_cycle} cycles, expected 15"
        elif c["path"] in ("dx_special", "scale_ovf"):
            cov.hit(("result", "ovf"))

    rep = cov.write()
    dut._log.info("fma: %d jobs passed; coverage %d/%d bins, holes: %s",
                  len(jobs), rep["hit"], rep["required"], rep["holes"])
    assert not rep["holes"], f"coverage holes: {rep['holes']}"
