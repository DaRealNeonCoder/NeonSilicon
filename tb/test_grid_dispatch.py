"""Exercise the documented 64/128-stream workloads at full dispatcher width."""
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb_tools.runner import get_runner

from model.neongrid import fp32


@cocotb.test()
async def dispatch(d):
    rng = random.Random(82)
    lanes = len(d.group_mask)
    cocotb.start_soon(Clock(d.clk, 10, unit="ns").start())

    async def edge():
        await RisingEdge(d.clk)
        await Timer(1, unit="ns")

    d.rst_n.value = d.route_valid.value = d.group_ready.value = 0
    d.rewind_expert.value = 0
    await edge()
    d.rst_n.value = 1
    for size, skew in [(64, False), (128, False), (128, True), (1, False)]:
        buckets = [[] for _ in range(32)]
        for i, sid in enumerate(rng.sample(range(128), size)):
            ids = [31, 1, 0, 17] if skew else rng.sample(range(32), 4)
            probs = list(map(fp32, [0.4, 0.3, 0.2, 0.1]))
            for e, p in zip(ids, probs):
                buckets[e].append((sid, p, e == min(ids)))
            assert int(d.route_ready.value)
            d.route_valid.value = 1
            d.route_last.value = int(i == size - 1)
            d.route_stream.value = sid
            d.route_ids.value = sum(e << (5*j) for j, e in enumerate(ids))
            d.route_prob.value = sum(p << (32*j) for j, p in enumerate(probs))
            await edge()
        d.route_valid.value = 0
        sent = 0
        # Replay one whole bucket for another projection without rerouting.
        replay_id = next(i for i, b in enumerate(buckets) if b)
        saved = list(buckets[replay_id])
        replayed = False
        for _ in range(500):
            if int(d.batch_done.value):
                break
            ready = rng.randrange(3) != 0
            d.group_ready.value = int(ready)
            d.rewind_expert.value = 0
            if int(d.group_valid.value):
                e = next(i for i, b in enumerate(buckets) if b)
                group = buckets[e][:lanes]
                assert int(d.expert.value) == e
                assert int(d.expert_last.value) == (len(buckets[e]) <= lanes)
                assert int(d.group_mask.value) == (1 << len(group)) - 1
                for t, (sid, p, first) in enumerate(group):
                    assert (int(d.group_stream.value) >> (7*t)) & 127 == sid
                    assert (int(d.group_prob.value) >> (32*t)) & 0xffffffff == p
                    assert (int(d.group_first.value) >> t) & 1 == first
                if ready:
                    sent += len(group)
                    del buckets[e][:lanes]
                    if e == replay_id and not buckets[e] and not replayed:
                        d.rewind_expert.value = 1
                        buckets[e] = list(saved)
                        replayed = True
            await edge()
        assert replayed and sent == size * 4 + len(saved) and int(d.batch_done.value)


@pytest.mark.parametrize("lanes", [8, 16])
def test_dispatch(tmp_path, lanes):
    runner = get_runner("verilator")
    top = "moe_batch_dispatcher"
    runner.build(sources=[Path(__file__).resolve().parents[1] / "rtl/moe/moe_batch_dispatcher.sv"],
                 hdl_toplevel=top, parameters={"TOKENS": lanes}, build_dir=tmp_path,
                 timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel=top, test_module="tb.test_grid_dispatch")
