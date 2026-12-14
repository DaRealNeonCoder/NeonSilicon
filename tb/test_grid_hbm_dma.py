"""Cocotb + pytest testbench for grid_hbm_dma (4-channel ping-pong HBM weight DMA)."""

from collections import deque
import hashlib
import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer
from tb.grid_sim import run_sim

ROWS = 16
GROUPS = 1
W = ROWS * 136 // 4          # 544 bits per channel
W_BYTES = W // 8             # 68 bytes per channel
STRIDE_BYTES = 4 * W_BYTES   # 272 bytes per 4-channel stripe beat
ADDR_BITS = 38
ADDR_MASK = (1 << ADDR_BITS) - 1
W_MASK = (1 << W) - 1


def hbm_word(addr: int) -> int:
    """Return deterministic pseudo-random W-bit data keyed by 38-bit byte address."""
    key = (addr & ADDR_MASK).to_bytes(5, "little")
    return int.from_bytes(hashlib.shake_128(key).digest(W_BYTES), "little") & W_MASK


def expected_beat(base: int, beat: int) -> int:
    """Return expected 4*W-bit striped weight word for one beat."""
    word = 0
    for c in range(4):
        addr = (base + c * W_BYTES + beat * STRIDE_BYTES) & ADDR_MASK
        word |= hbm_word(addr) << (c * W)
    return word


def expected_channel_addrs(base: int, blocks: int, channel: int) -> list[int]:
    """Return the exact sequence of 38-bit byte addresses requested on one stack."""
    return [(base + channel * W_BYTES + k * STRIDE_BYTES) & ADDR_MASK for k in range(blocks)]


class HbmModel:
    """4-stack in-order HBM model with per-stack random backpressure and variable latency."""

    def __init__(self, seed: int, ready_probs=None, lat_ranges=None):
        self.rng = random.Random(seed)
        self.ready_probs = list(ready_probs or (0.75, 0.55, 0.85, 0.45))
        self.lat_ranges = list(lat_ranges or ((1, 4), (2, 9), (1, 12), (3, 7)))
        self.cycle = 0
        self.queues: list[deque[tuple[int, int, int]]] = [deque() for _ in range(4)]
        self.last_deliver = [-1, -1, -1, -1]
        self.req_history: list[list[int]] = [[] for _ in range(4)]

    def flush(self) -> None:
        for q in self.queues:
            q.clear()
        self.last_deliver = [-1, -1, -1, -1]

    def inflight_counts(self) -> list[int]:
        return [len(q) for q in self.queues]

    def next_inputs(self) -> tuple[int, int, int]:
        req_ready = 0
        rsp_valid = 0
        rsp_data = 0
        for c in range(4):
            if self.rng.random() < self.ready_probs[c]:
                req_ready |= 1 << c
            if self.queues[c] and self.queues[c][0][0] <= self.cycle:
                rsp_valid |= 1 << c
                rsp_data |= self.queues[c][0][2] << (c * W)
        return req_ready, rsp_valid, rsp_data

    def step_posedge(self, rst_n: int, req_valid: int, req_ready: int, req_addr: int) -> None:
        if rst_n:
            for c in range(4):
                if self.queues[c] and self.queues[c][0][0] <= self.cycle:
                    self.queues[c].popleft()
                if ((req_valid >> c) & 1) and ((req_ready >> c) & 1):
                    addr = (req_addr >> (c * ADDR_BITS)) & ADDR_MASK
                    lo, hi = self.lat_ranges[c]
                    deliver = max(self.last_deliver[c] + 1, self.cycle + self.rng.randint(lo, hi))
                    self.last_deliver[c] = deliver
                    self.queues[c].append((deliver, addr, hbm_word(addr)))
                    self.req_history[c].append(addr)
        self.cycle += 1


async def step_cycle(
    dut,
    hbm: HbmModel,
    *,
    rst_n: int = 1,
    desc_valid: int = 0,
    desc_base: int = 0,
    desc_blocks: int = 1,
    desc_layer: int = 0,
    weight_ready: int = 1,
    replay: int = 0,
    req_ready_override: int | None = None,
    sample_outputs: bool = True,
):
    """Drive inputs before posedge, sample combinational outputs, and advance one clock."""
    req_ready, rsp_valid, rsp_data = hbm.next_inputs()
    if req_ready_override is not None:
        req_ready = req_ready_override
    if not rst_n:
        rsp_valid = 0
        rsp_data = 0

    dut.clk.value = 0
    dut.rst_n.value = rst_n
    dut.desc_valid.value = desc_valid
    dut.desc_base.value = desc_base & ADDR_MASK
    dut.desc_blocks.value = desc_blocks
    dut.desc_layer.value = desc_layer & 0x1F
    dut.req_ready.value = req_ready
    dut.rsp_valid.value = rsp_valid
    dut.rsp_data.value = rsp_data
    dut.weight_ready.value = weight_ready
    dut.replay.value = replay
    await Timer(5, unit="ns")

    if sample_outputs:
        req_valid = int(dut.req_valid.value)
        weight_valid = int(dut.weight_valid.value)
        obs = dict(
            desc_ready=int(dut.desc_ready.value),
            req_valid=req_valid,
            req_ready=req_ready,
            req_addr=int(dut.req_addr.value) if (rst_n and req_valid) else 0,
            weight_valid=weight_valid,
            weight_last=int(dut.weight_last.value),
            weight_layer=int(dut.weight_layer.value) if weight_valid else None,
            weights=int(dut.weights.value) if weight_valid else None,
        )
    else:
        obs = {}

    hbm.step_posedge(rst_n, obs.get("req_valid", 0), req_ready, obs.get("req_addr", 0))
    dut.clk.value = 1
    await Timer(5, unit="ns")
    return obs


async def reset_dut(dut, hbm: HbmModel, cycles: int = 2) -> None:
    hbm.flush()
    for idx in range(cycles):
        obs = await step_cycle(
            dut,
            hbm,
            rst_n=0,
            desc_valid=0,
            desc_blocks=1,
            weight_ready=0,
            sample_outputs=(idx > 0),
        )
        if idx > 0:
            assert obs["desc_ready"] == 0
            assert obs["req_valid"] == 0
            assert obs["weight_valid"] == 0


async def launch_and_drain(
    dut,
    hbm: HbmModel,
    rng: random.Random,
    base: int,
    blocks: int,
    layer: int,
    *,
    ready_prob: float = 0.65,
    max_cycles: int = 300,
) -> None:
    """Launch one descriptor and drain all beats while checking every valid word."""
    launched = False
    beat_idx = 0
    for _ in range(max_cycles):
        w_ready = 1 if rng.random() < ready_prob else 0
        obs = await step_cycle(
            dut,
            hbm,
            desc_valid=0 if launched else 1,
            desc_base=base,
            desc_blocks=blocks,
            desc_layer=layer,
            weight_ready=w_ready,
            replay=0,
        )
        if not launched and obs["desc_ready"]:
            launched = True
        if obs["weight_valid"]:
            assert obs["weight_layer"] == layer
            assert obs["weight_last"] == int(beat_idx == blocks - 1)
            assert obs["weights"] == expected_beat(base, beat_idx)
            if w_ready:
                beat_idx += 1
                if beat_idx == blocks:
                    return
    raise AssertionError("Timed out draining descriptor")


@cocotb.test()
async def test_independent_descriptors_and_ping_pong(dut):
    rng = random.Random(1001)
    hbm = HbmModel(seed=2002)
    await reset_dut(dut, hbm)

    descriptors = [
        (0x00_0000_1000, 8, 3),
        (0x12_3456_7800, 3, 17),
        (0x3F_FFFF_FF80, 16, 31),
        (0x00_0008_0040, 1, 0),
        (0x2A_AAAA_AA00, 5, 12),
        (0x07_0000_0004, 16, 9),
    ]

    issue_idx = 0
    draining = deque()
    beat_idx = 0
    ping_pong_observed = False
    both_banks_full_backpressure = False

    for _ in range(2000):
        if issue_idx < len(descriptors):
            d_base, d_blocks, d_layer = descriptors[issue_idx]
            d_valid = 1
        else:
            d_base, d_blocks, d_layer = 0, 1, 0
            d_valid = 0

        # Hold weight_ready=0 mid-drain on descriptor 0 until descriptor 1 is accepted
        # into the alternate bank so ping-pong overlap is guaranteed and directly checked.
        if draining and not ping_pong_observed and beat_idx == 1:
            w_ready = 0
        else:
            w_ready = 1 if rng.random() < 0.65 else 0

        obs = await step_cycle(
            dut,
            hbm,
            desc_valid=d_valid,
            desc_base=d_base,
            desc_blocks=d_blocks,
            desc_layer=d_layer,
            weight_ready=w_ready,
            replay=0,
        )

        if obs["weight_valid"]:
            assert draining, "weight_valid asserted with no active draining descriptor"
            act_base, act_blocks, act_layer = draining[0]
            assert obs["weight_layer"] == act_layer
            assert obs["weight_last"] == int(beat_idx == act_blocks - 1)
            assert obs["weights"] == expected_beat(act_base, beat_idx)
        else:
            assert obs["weight_last"] == 0

        if d_valid and obs["desc_ready"]:
            if obs["weight_valid"]:
                ping_pong_observed = True
            draining.append((d_base, d_blocks, d_layer))
            issue_idx += 1
        elif d_valid and len(draining) >= 2 and not obs["desc_ready"]:
            both_banks_full_backpressure = True

        if obs["weight_valid"] and w_ready:
            act_blocks = draining[0][1]
            if beat_idx == act_blocks - 1:
                assert obs["weight_last"] == 1
                draining.popleft()
                beat_idx = 0
            else:
                assert obs["weight_last"] == 0
                beat_idx += 1

        if issue_idx == len(descriptors) and not draining:
            break
    else:
        raise AssertionError("Timed out waiting for all descriptors to drain")

    assert ping_pong_observed, "Second descriptor was never accepted while first bank drained"
    assert both_banks_full_backpressure, "Expected desc_ready=0 while two banks were occupied"

    idle = await step_cycle(dut, hbm, desc_valid=0, desc_blocks=1, weight_ready=1)
    assert idle["weight_valid"] == 0
    assert idle["desc_ready"] == 1
    assert idle["req_valid"] == 0

    for c in range(4):
        exp_addrs = []
        for base, blocks, _ in descriptors:
            exp_addrs.extend(expected_channel_addrs(base, blocks, c))
        assert hbm.req_history[c] == exp_addrs


@cocotb.test()
async def test_bank_replay_no_refetch(dut):
    rng = random.Random(3003)
    hbm = HbmModel(seed=4004)
    await reset_dut(dut, hbm)

    base, blocks, layer = (0x05_1000_2000, 6, 21)

    # Launch and wait until the bank has completely filled and is ready to drain.
    launched = False
    for _ in range(200):
        obs = await step_cycle(
            dut,
            hbm,
            desc_valid=0 if launched else 1,
            desc_base=base,
            desc_blocks=blocks,
            desc_layer=layer,
            weight_ready=0,
            replay=0,
        )
        if not launched and obs["desc_ready"]:
            launched = True
        if obs["weight_valid"]:
            break
    else:
        raise AssertionError("Timed out waiting for bank fill before replay")

    assert launched
    assert hbm.inflight_counts() == [0, 0, 0, 0]
    req_counts_after_fill = [len(hbm.req_history[c]) for c in range(4)]
    assert req_counts_after_fill == [blocks] * 4

    # Drain for 3 consecutive replays (replay=1 on weight_last), then final drain (replay=0).
    for pass_idx in range(4):
        want_replay = 1 if pass_idx < 3 else 0
        beat_idx = 0
        while beat_idx < blocks:
            w_ready = 1 if rng.random() < 0.6 else 0
            is_last = beat_idx == blocks - 1
            replay_in = want_replay if is_last else rng.randrange(2)
            obs = await step_cycle(
                dut,
                hbm,
                desc_valid=0,
                desc_blocks=1,
                weight_ready=w_ready,
                replay=replay_in,
            )
            assert obs["req_valid"] == 0, f"Unexpected HBM refetch during replay pass {pass_idx}"
            assert obs["weight_valid"] == 1
            assert obs["weight_layer"] == layer
            assert obs["weight_last"] == int(is_last)
            assert obs["weights"] == expected_beat(base, beat_idx)
            if w_ready:
                beat_idx += 1

    assert [len(hbm.req_history[c]) for c in range(4)] == req_counts_after_fill

    # Verify bank freed after replay=0 and accepts the next descriptor.
    obs = await step_cycle(dut, hbm, desc_valid=0, desc_blocks=1, weight_ready=1, replay=0)
    assert obs["weight_valid"] == 0
    assert obs["desc_ready"] == 1

    await launch_and_drain(dut, hbm, rng, 0x19_8765_4320, 4, 5, ready_prob=0.7)


@cocotb.test()
async def test_mid_burst_reset_and_invalid_blocks(dut):
    rng = random.Random(5005)
    # Slow HBM responses initially so all 4 stacks accumulate inflight requests before reset.
    hbm = HbmModel(
        seed=6006,
        ready_probs=(1.0, 1.0, 1.0, 1.0),
        lat_ranges=((12, 18), (12, 18), (12, 18), (12, 18)),
    )
    await reset_dut(dut, hbm)

    # Invalid desc_blocks values (0 and 257) must hold desc_ready == 0 and never launch.
    for bad_blocks in (0, 257):
        for _ in range(2):
            obs = await step_cycle(
                dut,
                hbm,
                desc_valid=1,
                desc_base=0x1000,
                desc_blocks=bad_blocks,
                desc_layer=7,
            )
            assert obs["desc_ready"] == 0
            assert obs["req_valid"] == 0
            assert obs["weight_valid"] == 0

    for valid_blocks in (1, 256):
        obs = await step_cycle(dut, hbm, desc_valid=0, desc_blocks=valid_blocks)
        assert obs["desc_ready"] == 1

    # Launch a 16-beat burst and wait until every stack has >= 3 inflight requests.
    obs = await step_cycle(
        dut,
        hbm,
        desc_valid=1,
        desc_base=0x0A_0000_0000,
        desc_blocks=16,
        desc_layer=29,
    )
    assert obs["desc_ready"] == 1

    for _ in range(50):
        await step_cycle(dut, hbm, desc_valid=0, desc_blocks=1)
        if all(cnt >= 3 for cnt in hbm.inflight_counts()):
            break
    else:
        raise AssertionError(f"Expected all 4 stacks inflight, got {hbm.inflight_counts()}")

    # Assert reset mid-burst, flush HBM model, then release reset with normal random HBM timing.
    await reset_dut(dut, hbm, cycles=2)
    hbm.ready_probs = [0.75, 0.55, 0.85, 0.45]
    hbm.lat_ranges = [(1, 4), (2, 9), (1, 12), (3, 7)]
    hbm.req_history = [[] for _ in range(4)]

    obs = await step_cycle(dut, hbm, desc_valid=0, desc_blocks=1, weight_ready=1)
    assert obs["desc_ready"] == 1
    assert obs["req_valid"] == 0
    assert obs["weight_valid"] == 0

    # Subsequent descriptor must complete bit-exact with zero stale data.
    clean_base, clean_blocks, clean_layer = (0x22_3344_5500, 7, 14)
    await launch_and_drain(dut, hbm, rng, clean_base, clean_blocks, clean_layer, ready_prob=0.65)
    for c in range(4):
        assert hbm.req_history[c] == expected_channel_addrs(clean_base, clean_blocks, c)


def test_grid_hbm_dma(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sim = os.getenv("SIM", "verilator")
    build_args = (
        ["-Wall", "-Wno-TIMESCALEMOD", "-Wno-SYNCASYNCNET", "-Wno-PINCONNECTEMPTY"]
        if sim == "verilator"
        else []
    )
    run_sim(
        tmp_path,
        "tb.test_grid_hbm_dma",
        "grid_hbm_dma",
        sim=sim,
        sources=[root / "rtl/mem/weight_dma_burst.sv", root / "rtl/mem/grid_hbm_dma.sv"],
        timescale=("1ns", "1ps"),
        build_args=build_args,
    )
