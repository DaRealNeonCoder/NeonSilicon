import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer
import pytest

from glm54.model.glm54_types import KvRollbackCmd, LayerPhase
from glm54.model.stage_loop_sequencer import schedule


@cocotb.test()
async def traverse(dut):
    mini = bool(int(os.environ["TEST_MINI"]))
    rng = random.Random(5422)
    dut.clk.value = 0
    inputs = ("start_valid stage_i pass2_i count_i tail_i epoch_i draft_k_i "
              "op_ready done_i accept_valid accepted_i rollback_ready route_ready").split()
    for name in inputs:
        getattr(dut, name).value = 0

    async def tick():
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")
        dut.clk.value = 0
        await Timer(1, unit="ns")

    def check(**expected):
        for name, want in expected.items():
            got = int(getattr(dut,name).value)
            assert got == want, (name,got,want)

    async def operation(op):
        names = "layer_o phase_o mask_o dense_o gate_o save_entry_o replay_o draft_index_o"
        for delay in reversed(range(rng.randrange(1,4))):
            check(op_valid=1, route_valid=0, **dict(zip(names.split(),op)))
            dut.op_ready.value = delay == 0
            await tick()
        dut.op_ready.value = 0
        for _ in range(rng.randrange(3)):
            check(op_valid=0, route_valid=0, start_ready=0)
            await tick()
        dut.done_i.value = 1
        await tick()
        dut.done_i.value = 0

    dut.rst_n.value = 0
    await tick()
    dut.rst_n.value = 1
    dut.start_valid.value = 1
    for stage, second, width, tail in ((63,0,1,0),(0,1,1,0),(0,0,0,0),(0,0,5,0),(0,0,2,0xffffe)):
        dut.stage_i.value, dut.pass2_i.value = stage, second
        dut.count_i.value, dut.tail_i.value = width, tail
        await tick()
        check(start_ready=0, op_valid=0)
    dut.tail_i.value = 0
    await tick()
    check(op_valid=1)
    dut.rst_n.value = 0
    await tick()
    check(op_valid=0, rollback_valid=0, route_valid=0)
    dut.rst_n.value = 1

    for width in range(1,5):
        for accepted in range(1,width+1):
            drafts = (width+accepted) % 4
            tail = 0xfffff-width if accepted == width else 511
            for stage, phase, ops, extra, route in schedule(mini, width, drafts):
                dut.stage_i.value = stage
                dut.pass2_i.value = phase == LayerPhase.PHASE_LOOP_PASS2
                dut.start_valid.value = 1
                dut.count_i.value = width
                dut.draft_k_i.value = drafts
                dut.tail_i.value = tail
                dut.epoch_i.value = 255
                await Timer(1, unit="ns")
                check(start_ready=1)
                await tick()
                dut.start_valid.value = 0
                dut.stage_i.value = 63
                dut.count_i.value = 0
                dut.pass2_i.value = 0
                dut.draft_k_i.value = 0
                dut.tail_i.value = 0
                dut.epoch_i.value = 0
                for op in ops:
                    await operation(op)
                if route[1] == 0:
                    dut.accept_valid.value = 1
                    for bad in (0,width+1):
                        dut.accepted_i.value = bad
                        await tick()
                        check(accept_ready=0, rollback_valid=0)
                    dut.accepted_i.value = accepted
                    await Timer(1, unit="ns")
                    check(accept_ready=1)
                    await tick()
                    dut.accept_valid.value = 0
                    dut.accepted_i.value = 0
                    cmd = KvRollbackCmd(0,255,tail+accepted,accepted).pack()
                    for ready in (0,0,1):
                        check(rollback_valid=1, rollback_o=cmd, route_valid=0, op_valid=0)
                        dut.rollback_ready.value = ready
                        await tick()
                    dut.rollback_ready.value = 0
                    for op in extra:
                        await operation(op)
                for ready in (0,1):
                    check(route_valid=1, packet_o=route[0], destination_o=route[1],
                          next_phase_o=route[2], next_count_o=route[3], rollback_valid=0)
                    dut.route_ready.value = ready
                    await tick()
                dut.route_ready.value = 0
    await Timer(1, unit="ns")


@pytest.mark.parametrize("mini",[0,1])
def test_sequencer(tmp_path, mini):
    from tb.grid_sim import run_sim
    rtl = Path(__file__).resolve().parents[1]/"rtl"
    run_sim(tmp_path, "glm54.tb.test_stage_loop_sequencer", "stage_loop_sequencer",
            sim=os.getenv("SIM","verilator"), timescale=("1ns","1ps"), always=True,
            sources=[rtl/"glm54_pkg.sv", rtl/"ctrl/stage_loop_sequencer.sv"],
            parameters={"MINI":mini}, extra_env={"TEST_MINI":str(mini)})
