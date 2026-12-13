"""cocotb test for rtl/mx/e2m1_mul.sv against the golden model.

Run with pytest (see the Makefile). The pytest function at the bottom builds
the RTL with the simulator in $SIM (default verilator) and runs the cocotb
test below inside it.
"""

import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.mx import e2m1_mul_x2  # noqa: E402

W = int(os.environ.get("E2M1_W", "8"))
EXHAUSTIVE_MAX_W = 10   # 16 codes x 2^W activations; above this, sample


def activations():
    lo, hi = -(1 << (W - 1)), (1 << (W - 1)) - 1
    if W <= EXHAUSTIVE_MAX_W:
        return range(lo, hi + 1)
    rng = random.Random(1234)
    corners = [lo, lo + 1, -1, 0, 1, hi - 1, hi]
    return corners + [rng.randint(lo, hi) for _ in range(4096)]


@cocotb.test()
async def every_code_times_activations(dut):
    """Each of the 16 E2M1 codes times every W-bit activation (or a sample)."""
    mask = (1 << W) - 1
    failures = []
    checked = 0
    for code in range(16):
        for a in activations():
            dut.a.value = a & mask
            dut.w.value = code
            await Timer(1, unit="ns")
            got = dut.p2.value.to_signed()
            want = e2m1_mul_x2(a, code)
            checked += 1
            if got != want and len(failures) < 10:
                failures.append(f"a={a} w={code:04b}: got {got}, want {want}")
    dut._log.info("checked %d products at W=%d", checked, W)
    assert not failures, "\n".join(failures)


def test_e2m1_mul(tmp_path):
    """pytest entry point: build the RTL and run the cocotb test above."""
    from tb.grid_sim import run_sim

    sim = os.environ.get("SIM", "verilator")
    run_sim(
        tmp_path, "tb.test_e2m1_mul", "e2m1_mul", sim=sim,
        sources=[ROOT / "rtl" / "mx" / "e2m1_mul.sv"],
        parameters={"W": W},
        timescale=("1ns", "1ps"),
        always=True,
        extra_env={"E2M1_W": str(W)},
    )
