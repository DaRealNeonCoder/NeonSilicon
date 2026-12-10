"""cocotb + pytest verification of rtl/ctrl/layer_sequencer.sv against model/layer_sequencer.py."""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from layer_sequencer import LayerSequencerModel, STATE_TO_SUBBLOCK, SeqState  # noqa: E402

SUBBLOCKS = list(STATE_TO_SUBBLOCK.values())


def _drive_inputs(dut, start: int, num_layers: int, token_pos_in: int, ready: dict[str, int], done: dict[str, int]) -> None:
    dut.start.value = start
    dut.num_layers.value = num_layers
    dut.token_pos_in.value = token_pos_in
    for name in SUBBLOCKS:
        getattr(dut, f"{name}_ready").value = ready.get(name, 0)
        getattr(dut, f"{name}_done").value = done.get(name, 0)


def _check_outputs(dut, exp, cycle: int) -> None:
    assert int(dut.state_out.value) == int(exp.state), f"cycle {cycle}: state_out {int(dut.state_out.value)} != {int(exp.state)}"
    assert int(dut.busy.value) == exp.busy, f"cycle {cycle}: busy {int(dut.busy.value)} != {exp.busy}"
    assert int(dut.done.value) == exp.done, f"cycle {cycle}: done {int(dut.done.value)} != {exp.done}"
    assert int(dut.layer_idx.value) == exp.layer_idx, f"cycle {cycle}: layer_idx {int(dut.layer_idx.value)} != {exp.layer_idx}"
    assert int(dut.token_pos.value) == exp.token_pos, f"cycle {cycle}: token_pos {int(dut.token_pos.value)} != {exp.token_pos}"
    assert int(dut.expert_slot.value) == exp.expert_slot, f"cycle {cycle}: expert_slot {int(dut.expert_slot.value)} != {exp.expert_slot}"
    for name in SUBBLOCKS:
        got_v = int(getattr(dut, f"{name}_valid").value)
        exp_v = exp.valids[name]
        assert got_v == exp_v, f"cycle {cycle}: {name}_valid {got_v} != {exp_v}"


async def reset_dut(dut, model: LayerSequencerModel) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst_n.value = 0
    _drive_inputs(dut, 0, 0, 0, {}, {})
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    model.reset()
    _check_outputs(dut, model.outputs(), 0)


async def run_sequence(
    dut,
    model: LayerSequencerModel,
    num_layers: int,
    token_pos: int,
    rng: random.Random,
    max_stall: int = 0,
    max_lat: int = 0,
) -> int:
    ready = {name: 1 for name in SUBBLOCKS}
    done = {name: 1 for name in SUBBLOCKS}
    _drive_inputs(dut, 1, num_layers, token_pos, ready, done)

    cycle = 0
    seen_done = False
    expert_slots_seen = set()

    while not seen_done:
        cycle += 1
        assert cycle < 50000, f"Timeout waiting for DONE (num_layers={num_layers})"
        await FallingEdge(dut.clk)

        # Sample inputs that were active at the rising edge
        start_val = int(dut.start.value)
        nl_val = int(dut.num_layers.value)
        tp_val = int(dut.token_pos_in.value)
        exp = model.step(start_val, nl_val, tp_val, ready, done)
        _check_outputs(dut, exp, cycle)

        if exp.state == SeqState.EXPERT_LOOP:
            expert_slots_seen.add(exp.expert_slot)
        if exp.done:
            seen_done = True

        # Prepare next-cycle random ready/done backpressure
        ready = {name: (1 if max_stall == 0 else int(rng.random() > 0.35)) for name in SUBBLOCKS}
        done = {name: (1 if max_lat == 0 else int(rng.random() > 0.45)) for name in SUBBLOCKS}
        _drive_inputs(dut, 0, num_layers, token_pos, ready, done)

    # Verify return to IDLE on next cycle
    await FallingEdge(dut.clk)
    exp = model.step(0, num_layers, token_pos, ready, done)
    _check_outputs(dut, exp, cycle + 1)
    assert exp.state == SeqState.IDLE

    if num_layers > 0:
        assert expert_slots_seen == {0, 1, 2, 3}, f"Expected all 4 expert slots, saw {expert_slots_seen}"
    return cycle


@cocotb.test()
async def test_zero_layers(dut):
    model = LayerSequencerModel()
    await reset_dut(dut, model)
    await run_sequence(dut, model, num_layers=0, token_pos=42, rng=random.Random(1))


@cocotb.test()
async def test_single_layer_fast(dut):
    model = LayerSequencerModel()
    await reset_dut(dut, model)
    await run_sequence(dut, model, num_layers=1, token_pos=7, rng=random.Random(2))


@cocotb.test()
async def test_t4_8_layers(dut):
    model = LayerSequencerModel()
    await reset_dut(dut, model)
    await run_sequence(dut, model, num_layers=8, token_pos=127, rng=random.Random(3), max_stall=2, max_lat=3)


@cocotb.test()
async def test_gpt_oss_24_layers_random_backpressure(dut):
    model = LayerSequencerModel()
    await reset_dut(dut, model)
    await run_sequence(dut, model, num_layers=24, token_pos=1024, rng=random.Random(42), max_stall=3, max_lat=4)


def test_layer_sequencer_rtl():
    sim = os.environ.get("SIM", "verilator")
    try:
        from cocotb_tools.runner import get_runner
    except ImportError:
        from cocotb.runner import get_runner

    runner = get_runner(sim)
    runner.build(
        sources=[ROOT / "rtl" / "ctrl" / "layer_sequencer.sv"],
        hdl_toplevel="layer_sequencer",
        always=True,
        build_args=["-Wall"] if sim == "verilator" else [],
    )
    runner.test(
        hdl_toplevel="layer_sequencer",
        test_module="tb.test_layer_sequencer",
    )
