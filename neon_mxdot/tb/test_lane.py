"""V2a: mxdot_lane, exhaustive (16 codes x 256 activations)."""
from __future__ import annotations

import cocotb
from cocotb.triggers import Timer

from common import sval
from mxdot_model import e2m1_value


@cocotb.test()
async def lane_exhaustive(dut):
    bad = 0
    for code in range(16):
        for x in range(-128, 128):
            dut.code.value = code
            dut.x.value = x & 0xFF
            await Timer(1, "ns")
            got, want = sval(dut.p), e2m1_value(code) * x
            if got != want:
                bad += 1
                dut._log.error("code=%d x=%d: got %d want %d", code, x, got, want)
    assert bad == 0, f"{bad} of 4096 lane products wrong"
