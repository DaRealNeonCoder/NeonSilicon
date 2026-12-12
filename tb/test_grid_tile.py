"""Full-size block dots with shared weights, back-to-back loads and sparse masks."""
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb_tools.runner import get_runner

from neon_mxdot.model.mxdot_model import block_dot


@cocotb.test()
async def block_stream(d):
    rng = random.Random(218)
    tokens = len(d.mask)
    cocotb.start_soon(Clock(d.clk, 10, unit="ns").start())
    d.rst_n.value = d.in_valid.value = d.load.value = 0
    await RisingEdge(d.clk)
    await Timer(1, unit="ns")
    d.rst_n.value = 1
    pending = [None, None]
    for i in range(26):
        load = i in (0, 1) or i % 3 == 2
        if load:
            rows = [bytes([0x77 if i == 0 else 0xff]*16) if i < 2
                    else rng.randbytes(16) for _ in range(16)]
            scales = rng.randbytes(16)
            data = b"".join(w + bytes([e]) for w, e in zip(rows, scales))
        mask = (1 << tokens)-1 if i < 2 else rng.randrange(1 << tokens)
        x = [[-128]*32 if i < 2 else [rng.randrange(-128, 128) for _ in range(32)]
             for _ in range(tokens)]
        valid = i < 24 and i % 7 != 4
        d.in_valid.value = int(valid)
        d.load.value = int(load)
        d.weights.value = int.from_bytes(data if load else bytes(len(data)), "little")
        d.xq.value = int.from_bytes(bytes(a & 255 for row in x for a in row), "little")
        d.mask.value = mask
        dots = sum((block_dot(w, x[t]) & 0x1ffff) << (17*(16*t+r))
                   for t in range(tokens) if mask & (1 << t) for r, w in enumerate(rows))
        pending.append((dots, int.from_bytes(scales, "little"), mask) if valid else None)
        await RisingEdge(d.clk)
        await Timer(1, unit="ns")
        want = pending.pop(0)
        assert int(d.out_valid.value) == (want is not None)
        if want:
            assert (int(d.dots.value), int(d.scales.value), int(d.out_mask.value)) == want


@pytest.mark.parametrize("tokens", [8, 16])
def test_grid_tile(tmp_path, tokens):
    runner = get_runner("icarus")
    top = "mxdot_gemm_tile"
    runner.build(sources=[Path(__file__).resolve().parents[1] / "rtl/mx/mxdot_gemm_tile.sv"],
                 hdl_toplevel=top, parameters={"TOKENS": tokens}, build_dir=tmp_path,
                 timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel=top, test_module="tb.test_grid_tile")
