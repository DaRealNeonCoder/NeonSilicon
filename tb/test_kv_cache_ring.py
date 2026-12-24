"""cocotb verification of rtl/attn/kv_cache_ring.sv against model/kv_cache.py."""
from __future__ import annotations

import os
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.kv_cache import (
    NUM_LAYERS,
    WINDOW_SIZE,
    KVCacheRingModel,
    gpt_oss_20b_layer_is_sliding,
)


async def _reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.clear_all.value = 0
    dut.layer_clear_valid.value = 0
    dut.layer_clear_id.value = 0
    dut.append_valid.value = 0
    dut.append_layer.value = 0
    dut.append_sliding_en.value = 0
    dut.iter_start.value = 0
    dut.iter_layer.value = 0
    dut.iter_sliding_en.value = 0
    dut.iter_next.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def _append_many(dut, mdl: KVCacheRingModel, operations):
    """Drive a stream just after rising edges so SDF input delay matches SDC."""
    operations = iter(operations)
    current = next(operations, None)
    if current is None:
        return

    await RisingEdge(dut.clk)
    await Timer(1, unit="ps")
    dut.append_valid.value = 1
    dut.append_layer.value = current[0]
    dut.append_sliding_en.value = 1 if current[1] else 0

    while current is not None:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ps")

        following = next(operations, None)
        if following is None:
            dut.append_valid.value = 0
        else:
            dut.append_valid.value = 1
            dut.append_layer.value = following[0]
            dut.append_sliding_en.value = 1 if following[1] else 0

        await FallingEdge(dut.clk)
        want = mdl.append(current[0], current[1])
        assert int(dut.wr_valid.value) == 1
        assert int(dut.wr_layer.value) == want.layer_id
        assert int(dut.wr_slot_idx.value) == want.slot_idx
        assert int(dut.wr_token_pos.value) == want.token_pos
        assert int(dut.wr_evicted.value) == (1 if want.evicted else 0)
        current = following


async def _clear_layer(dut, mdl: KVCacheRingModel, layer_id: int):
    await RisingEdge(dut.clk)
    await Timer(1, unit="ps")
    dut.layer_clear_valid.value = 1
    dut.layer_clear_id.value = layer_id
    await RisingEdge(dut.clk)
    await Timer(1, unit="ps")
    dut.layer_clear_valid.value = 0
    await FallingEdge(dut.clk)
    mdl.clear_layer(layer_id)


async def _clear_all(dut, mdl: KVCacheRingModel):
    await RisingEdge(dut.clk)
    await Timer(1, unit="ps")
    dut.clear_all.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ps")
    dut.clear_all.value = 0
    await FallingEdge(dut.clk)
    mdl.clear_all()


async def _iter_read_and_check(dut, mdl: KVCacheRingModel, layer_id: int, sliding_en: bool):
    want = mdl.iter_read(layer_id, sliding_en)

    await RisingEdge(dut.clk)
    await Timer(1, unit="ps")
    dut.iter_start.value = 1
    dut.iter_layer.value = layer_id
    dut.iter_sliding_en.value = 1 if sliding_en else 0
    await RisingEdge(dut.clk)
    await Timer(1, unit="ps")
    dut.iter_start.value = 0
    dut.iter_next.value = 1
    await FallingEdge(dut.clk)

    if not want:
        assert int(dut.iter_busy.value) == 0
        assert int(dut.rd_valid.value) == 0
        dut.iter_next.value = 0
        return

    got = []
    while int(dut.iter_busy.value):
        assert int(dut.rd_valid.value) == 1
        got.append(
            (
                int(dut.rd_layer.value),
                int(dut.rd_slot_idx.value),
                int(dut.rd_token_pos.value),
                int(dut.rd_is_first.value) == 1,
                int(dut.rd_is_last.value) == 1,
            )
        )
        await RisingEdge(dut.clk)
        await Timer(1, unit="ps")
        dut.iter_next.value = 1
        await FallingEdge(dut.clk)

    dut.iter_next.value = 0
    assert int(dut.rd_valid.value) == 0
    want_tuples = [
        (e.layer_id, e.slot_idx, e.token_pos, e.is_first, e.is_last) for e in want
    ]
    assert got == want_tuples, f"layer {layer_id} mismatch: got {got[:5]} != want {want_tuples[:5]}"


@cocotb.test()
async def test_kv_cache_ring_directed(dut):
    await _reset(dut)
    mdl = KVCacheRingModel()

    # 1. Empty read
    await _iter_read_and_check(dut, mdl, 0, True)
    await _iter_read_and_check(dut, mdl, 1, False)

    # 2. Sliding-window fill & wrap-around eviction (128 + 45 = 173 tokens)
    await _append_many(dut, mdl, [(0, True)] * (WINDOW_SIZE + 45))
    await _iter_read_and_check(dut, mdl, 0, True)

    # 3. Full-attention beyond sliding window (300 tokens)
    await _append_many(dut, mdl, [(1, False)] * 300)
    await _iter_read_and_check(dut, mdl, 1, False)

    # 4. Single-layer clear leaves other layers intact
    await _clear_layer(dut, mdl, 0)
    await _iter_read_and_check(dut, mdl, 0, True)
    await _iter_read_and_check(dut, mdl, 1, False)

    # 5. Clear all
    await _clear_all(dut, mdl)
    await _iter_read_and_check(dut, mdl, 1, False)


@cocotb.test()
async def test_kv_cache_ring_24_layer_trace(dut):
    await _reset(dut)
    mdl = KVCacheRingModel()

    # 300-token decode across all 24 alternating layers
    for t in range(300):
        ops = [
            (layer, gpt_oss_20b_layer_is_sliding(layer))
            for layer in range(NUM_LAYERS)
        ]
        await _append_many(dut, mdl, ops)
        # Spot-check read iterator mid-stream across wrap boundary
        if t in (0, 127, 128, 200):
            await _iter_read_and_check(dut, mdl, 0, True)
            await _iter_read_and_check(dut, mdl, 1, False)

    # Verify all 24 layers at the end
    for layer in range(NUM_LAYERS):
        await _iter_read_and_check(dut, mdl, layer, gpt_oss_20b_layer_is_sliding(layer))
