"""Transaction timing and independent retirement of shared SRAM reads."""

import pytest

from model.grid_dma_sram import GridDmaSram


STRIPES = [(1 << 34815) | (i + 1) for i in range(8)]


def test_load_stall_and_independent_completion():
    model = GridDmaSram(STRIPES)
    assert model.step(True, True, 1, 3).desc_ready == 3
    stall = model.step(True, False, 0, 3, load=True)
    assert (stall.req_valid, stall.grant, stall.req_addr) == (3, 0, 4352)
    read = model.step(True, False, 0, 3)
    assert (read.grant, read.rsp_valid, read.out_valid) == (3, False, 0)
    rsp = model.step(True, False, 0, 3, load=True)
    assert (rsp.rsp_valid, rsp.rsp_data, rsp.out_valid) == (True, STRIPES[0], 0)
    first = model.step(True, False, 0, 1)
    assert (first.out_valid, first.out_last, first.done) == (3, 3, 0)
    assert first.out_data == (STRIPES[0], STRIPES[0])
    second = model.step(True, True, 2, 2)
    assert (second.desc_ready, second.done, second.out_last) == (1, 1, 2)
    assert second.out_data[1] == STRIPES[0]
    restart = model.step(True, True, 2, 3)
    assert (restart.desc_ready, restart.done, restart.grant) == (3, 2, 0)
    assert model.step(True, False, 0, 3).done == 0


def test_slowest_reader_limits_grants():
    model = GridDmaSram(STRIPES)
    model.step(True, True, 8, 0)
    addresses = []
    outputs = [[], []]
    for cycle in range(20):
        ready = 1 if cycle < 7 else 3
        state = model.step(True, False, 0, ready)
        if 4 <= cycle <= 7:
            assert (state.req_valid, state.grant) == (1, 0)
        if state.grant:
            addresses.append(state.req_addr)
        for i in range(2):
            if ready & state.out_valid & (1 << i):
                outputs[i].append(state.out_data[i])
    assert addresses == [4352 + i * 17408 for i in range(8)]
    assert outputs == [STRIPES, STRIPES]


@pytest.mark.parametrize("cycles", [1, 3, 6])
def test_reset_discards_inflight_and_queued_reads(cycles):
    model = GridDmaSram(STRIPES)
    model.step(True, True, 8, 0)
    for _ in range(cycles):
        model.step(True, False, 0, 1)
    model.step(False, False, 0, 0)
    idle = model.step(True, True, 1, 3)
    assert (idle.desc_ready, idle.rsp_valid, idle.out_valid, idle.done) == (3, False, 0, 0)
    assert model.step(True, False, 0, 3).req_addr == 4352
    assert model.step(True, False, 0, 3).rsp_data == STRIPES[0]
