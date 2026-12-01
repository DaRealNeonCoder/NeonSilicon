"""Helpers shared by the cocotb testbenches.

Timing convention: every testbench drives inputs and samples outputs on the falling edge of the
clock. Registered outputs are stable then, and inputs set there are what the next rising edge
samples, so no test depends on simulator event ordering around the rising edge.
"""
from __future__ import annotations

import inspect
import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
from engine_path import add_engine_tests_to_path  # noqa: E402  (model/ is on sys.path above)
add_engine_tests_to_path()   # the neonML engine's llm_formats.py, see model/engine_path.py

import cocotb  # noqa: E402
from cocotb.clock import Clock  # noqa: E402
from cocotb.triggers import FallingEdge  # noqa: E402

PERIOD_NS = 20  # 50 MHz, the M4 timing target


def sval(handle) -> int:
    v = handle.value
    return v.to_signed() if hasattr(v, "to_signed") else v.signed_integer


def uval(handle) -> int:
    v = handle.value
    if hasattr(v, "to_unsigned"):   # cocotb 2.x LogicArray
        return v.to_unsigned()
    if hasattr(v, "integer"):       # cocotb 1.x BinaryValue
        return v.integer
    return int(v)                   # cocotb 2.x single-bit Logic


def start_clock(clk) -> None:
    try:
        c = Clock(clk, PERIOD_NS, unit="ns")
    except TypeError:  # cocotb 1.x
        c = Clock(clk, PERIOD_NS, units="ns")
    r = c.start()
    if inspect.iscoroutine(r):
        cocotb.start_soon(r)


def make_rng(dut, name: str) -> random.Random:
    seed = int(os.environ.get("SEED", random.randrange(1 << 31)))
    dut._log.info("%s: SEED=%d (set SEED to replay)", name, seed)
    return random.Random(seed)


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


async def cycles(dut, n: int) -> None:
    for _ in range(n):
        await FallingEdge(dut.clk)


class Coverage:
    """Functional coverage: required bins, hit counts, holes, written to cov_<name>.json."""

    def __init__(self, name: str):
        self.name = name
        self.hits: Counter = Counter()
        self.required: set = set()
        self.excluded: dict = {}

    def require(self, *bins) -> None:
        self.required.update(bins)

    def exclude(self, b, reason: str) -> None:
        self.excluded[b] = reason
        self.required.discard(b)

    def hit(self, b) -> None:
        self.hits[b] += 1

    def holes(self) -> list:
        return sorted((b for b in self.required if self.hits[b] == 0), key=str)

    def write(self) -> dict:
        out_dir = os.environ.get("COV_DIR", os.getcwd())
        os.makedirs(out_dir, exist_ok=True)
        rep = {
            "name": self.name,
            "required": len(self.required),
            "hit": sum(1 for b in self.required if self.hits[b] > 0),
            "holes": [str(b) for b in self.holes()],
            "excluded": {str(k): v for k, v in self.excluded.items()},
            "counts": {str(k): v for k, v in sorted(self.hits.items(), key=lambda kv: str(kv[0]))},
        }
        with open(os.path.join(out_dir, f"cov_{self.name}.json"), "w") as f:
            json.dump(rep, f, indent=1)
        return rep
