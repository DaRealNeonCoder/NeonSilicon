"""Integrated 4-stack HBM DMA + grid_axi_read cocotb + pytest testbench."""

from collections import deque
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer

from model.grid_axi_read import local_araddr
from tb.grid_sim import run_sim

ROWS = 16
GROUPS = 1
PORTS = 1
DATA_W = 512
BEATS = 2048 // DATA_W             # 4 beats per 2048-bit fragment
DATA_BYTES = DATA_W // 8           # 64 bytes per AXI R beat
DATA_MASK = (1 << DATA_W) - 1

W = ROWS * 136 // 4                # 544 bits per channel
W_BYTES = W // 8                   # 68 bytes per channel
STRIDE_BYTES = 4 * W_BYTES         # 272 bytes per 4-channel stripe beat
ADDR_BITS = 38
ADDR_MASK = (1 << ADDR_BITS) - 1
W_MASK = (1 << W) - 1


def axi_beat_data(stack: int, tx_id: int, araddr: int, beat: int) -> int:
    """Return deterministic 512-bit AXI R beat keyed by (stack, tx_id, araddr, beat)."""
    key = f"{stack}:{tx_id}:{araddr:#x}:{beat}".encode("ascii")
    return int.from_bytes(hashlib.shake_128(key).digest(DATA_BYTES), "little") & DATA_MASK


def expected_channel_addrs(base: int, blocks: int, channel: int) -> list[int]:
    """Return the exact sequence of 38-bit byte addresses requested on one stack."""
    return [(base + channel * W_BYTES + k * STRIDE_BYTES) & ADDR_MASK for k in range(blocks)]


def expected_channel_word(stack: int, tx_id: int, req_addr: int) -> int:
    """Return expected W-bit word sliced from a reassembled 2048-bit AXI fragment."""
    araddr = local_araddr(req_addr, PORTS)
    frag = 0
    for b in range(BEATS):
        frag |= axi_beat_data(stack, tx_id, araddr, b) << (b * DATA_W)
    return frag & W_MASK


def expected_weight_beat(base: int, tx_starts: list[int], beat: int) -> int:
    """Return expected 4*W-bit striped weight word for one beat."""
    word = 0
    for c in range(4):
        req_addr = (base + c * W_BYTES + beat * STRIDE_BYTES) & ADDR_MASK
        word |= expected_channel_word(c, tx_starts[c] + beat, req_addr) << (c * W)
    return word


@dataclass
class RBeat:
    deliver_cycle: int
    data: int
    rlast: int
    rresp: int


class FourStackAxiSlave:
    """4-stack in-order AXI4 read slave with staggered arready and variable R latency."""

    def __init__(
        self,
        seed: int,
        *,
        arready_probs=(0.75, 0.50, 0.85, 0.40),
        lat_ranges=((1, 4), (2, 9), (1, 12), (3, 7)),
        inter_beat_gap: int = 2,
    ):
        self.rng = random.Random(seed)
        self.arready_probs = list(arready_probs)
        self.lat_ranges = list(lat_ranges)
        self.inter_beat_gap = inter_beat_gap
        self.cycle = 0
        self.r_queues: list[deque[RBeat]] = [deque() for _ in range(4)]
        self.last_deliver = [-1, -1, -1, -1]
        self.ar_count = [0, 0, 0, 0]
        self.ar_history: list[list[int]] = [[] for _ in range(4)]
        self.expected_ar: list[deque[int]] = [deque() for _ in range(4)]
        # Map (stack, tx_id, beat) -> rresp value for fault injection tests.
        self.rresp_inject: dict[tuple[int, int, int], int] = {}

    def flush_inflight(self) -> None:
        """Drop all pending R responses and expected ARs on reset."""
        for c in range(4):
            self.r_queues[c].clear()
            self.expected_ar[c].clear()
        self.last_deliver = [-1, -1, -1, -1]

    def expect_descriptor(self, base: int, blocks: int) -> list[int]:
        """Register expected AR addresses for a launched descriptor and return starting tx_ids."""
        starts = []
        for c in range(4):
            starts.append(self.ar_count[c] + len(self.expected_ar[c]))
            for addr in expected_channel_addrs(base, blocks, c):
                self.expected_ar[c].append(local_araddr(addr, PORTS))
        return starts

    def inflight_r_beats(self) -> list[int]:
        return [len(q) for q in self.r_queues]

    def next_inputs(self, arready_override: int | None = None) -> tuple[int, int, int, int, int]:
        """Compute pre-posedge AXI slave inputs (arready, rvalid, rlast, rresp, rdata)."""
        arready = 0
        rvalid = 0
        rlast = 0
        rresp = 0
        rdata = 0
        for c in range(4):
            if arready_override is None:
                if self.rng.random() < self.arready_probs[c]:
                    arready |= 1 << c
            else:
                arready = arready_override & 0xF
            if self.r_queues[c] and self.r_queues[c][0].deliver_cycle <= self.cycle:
                beat = self.r_queues[c][0]
                rvalid |= 1 << c
                rlast |= beat.rlast << c
                rresp |= (beat.rresp & 0x3) << (2 * c)
                rdata |= (beat.data & DATA_MASK) << (c * DATA_W)
        return arready, rvalid, rlast, rresp, rdata

    def step_posedge(
        self,
        rst_n: int,
        *,
        arvalid: int,
        arready: int,
        araddr: int,
        arlen: int,
        arsize: int,
        arburst: int,
        rvalid: int,
        rready: int,
    ) -> None:
        """Check active AR channels and advance R queues across posedge clk."""
        if rst_n:
            for c in range(4):
                if ((rvalid >> c) & 1) and ((rready >> c) & 1):
                    self.r_queues[c].popleft()

                if (arvalid >> c) & 1:
                    c_araddr = (araddr >> (c * ADDR_BITS)) & ADDR_MASK
                    c_arlen = (arlen >> (c * 8)) & 0xFF
                    c_arsize = (arsize >> (c * 3)) & 0x7
                    c_arburst = (arburst >> (c * 2)) & 0x3
                    assert c_arlen == BEATS - 1
                    assert c_arsize == 6
                    assert c_arburst == 1
                    assert self.expected_ar[c], f"Unexpected AR on stack {c}"
                    assert c_araddr == self.expected_ar[c][0], (
                        f"Stack {c} araddr mismatch: got {c_araddr:#x}, "
                        f"expected {self.expected_ar[c][0]:#x}"
                    )

                if ((arvalid >> c) & 1) and ((arready >> c) & 1):
                    c_araddr = (araddr >> (c * ADDR_BITS)) & ADDR_MASK
                    self.expected_ar[c].popleft()
                    tx_id = self.ar_count[c]
                    self.ar_count[c] += 1
                    self.ar_history[c].append(c_araddr)

                    lo, hi = self.lat_ranges[c]
                    deliver = max(self.last_deliver[c] + 1, self.cycle + self.rng.randint(lo, hi))
                    for b in range(BEATS):
                        if b > 0:
                            gap = self.rng.randint(0, self.inter_beat_gap) if self.inter_beat_gap else 0
                            deliver = max(self.last_deliver[c] + 1, deliver + 1 + gap)
                        self.last_deliver[c] = deliver
                        self.r_queues[c].append(
                            RBeat(
                                deliver_cycle=deliver,
                                data=axi_beat_data(c, tx_id, c_araddr, b),
                                rlast=1 if b == BEATS - 1 else 0,
                                rresp=self.rresp_inject.pop((c, tx_id, b), 0),
                            )
                        )
        self.cycle += 1


async def step_cycle(
    dut,
    axi: FourStackAxiSlave,
    *,
    rst_n: int = 1,
    desc_valid: int = 0,
    desc_base: int = 0,
    desc_blocks: int = 1,
    desc_layer: int = 0,
    weight_ready: int = 1,
    replay: int = 0,
    arready_override: int | None = None,
    sample_outputs: bool = True,
) -> dict:
    """Drive DUT and AXI inputs before posedge, sample outputs, and advance one clock."""
    arready, rvalid, rlast, rresp, rdata = axi.next_inputs(arready_override)
    if not rst_n:
        rvalid = 0
        rlast = 0
        rresp = 0
        rdata = 0

    dut.clk.value = 0
    dut.rst_n.value = rst_n
    dut.desc_valid.value = desc_valid
    dut.desc_base.value = desc_base & ADDR_MASK
    dut.desc_blocks.value = desc_blocks
    dut.desc_layer.value = desc_layer & 0x1F
    dut.weight_ready.value = weight_ready
    dut.replay.value = replay
    dut.arready.value = arready
    dut.rvalid.value = rvalid
    dut.rlast.value = rlast
    dut.rresp.value = rresp
    dut.rdata.value = rdata
    await Timer(5, unit="ns")

    if sample_outputs:
        arvalid_val = int(dut.arvalid.value)
        weight_valid_val = int(dut.weight_valid.value)
        obs = dict(
            desc_ready=int(dut.desc_ready.value),
            req_valid=int(dut.req_valid.value),
            req_ready=int(dut.req_ready.value),
            rsp_valid=int(dut.rsp_valid.value),
            arvalid=arvalid_val,
            arready=arready,
            araddr=int(dut.araddr.value) if (rst_n and arvalid_val) else 0,
            arlen=int(dut.arlen.value) if (rst_n and arvalid_val) else 0,
            arsize=int(dut.arsize.value) if (rst_n and arvalid_val) else 0,
            arburst=int(dut.arburst.value) if (rst_n and arvalid_val) else 0,
            rvalid=rvalid,
            rready=int(dut.rready.value),
            rresp=rresp,
            fault=int(dut.fault.value),
            weight_valid=weight_valid_val,
            weight_last=int(dut.weight_last.value),
            weight_layer=int(dut.weight_layer.value) if weight_valid_val else None,
            weights=int(dut.weights.value) if weight_valid_val else None,
        )
    else:
        obs = {}

    axi.step_posedge(
        rst_n,
        arvalid=obs.get("arvalid", 0),
        arready=arready,
        araddr=obs.get("araddr", 0),
        arlen=obs.get("arlen", 0),
        arsize=obs.get("arsize", 0),
        arburst=obs.get("arburst", 0),
        rvalid=rvalid,
        rready=obs.get("rready", 0),
    )

    dut.clk.value = 1
    await Timer(5, unit="ns")
    return obs


async def reset_dut(dut, axi: FourStackAxiSlave, cycles: int = 2) -> None:
    axi.flush_inflight()
    for idx in range(cycles):
        obs = await step_cycle(
            dut,
            axi,
            rst_n=0,
            desc_valid=0,
            desc_blocks=1,
            weight_ready=0,
            sample_outputs=(idx > 0),
        )
        if idx > 0:
            assert obs["desc_ready"] == 0
            assert obs["req_valid"] == 0
            assert obs["arvalid"] == 0
            assert obs["weight_valid"] == 0
            assert obs["fault"] == 0


async def launch_and_drain(
    dut,
    axi: FourStackAxiSlave,
    rng: random.Random,
    base: int,
    blocks: int,
    layer: int,
    *,
    ready_prob: float = 0.65,
    max_cycles: int = 600,
) -> list[int]:
    """Launch one descriptor, verify bit-exact weights, and return starting tx_ids."""
    launched = False
    tx_starts: list[int] | None = None
    beat_idx = 0
    for _ in range(max_cycles):
        w_ready = 1 if rng.random() < ready_prob else 0
        obs = await step_cycle(
            dut,
            axi,
            desc_valid=0 if launched else 1,
            desc_base=base,
            desc_blocks=blocks,
            desc_layer=layer,
            weight_ready=w_ready,
            replay=0,
        )
        assert obs["fault"] == 0
        if not launched and obs["desc_ready"]:
            launched = True
            tx_starts = axi.expect_descriptor(base, blocks)
        if obs["weight_valid"]:
            assert tx_starts is not None
            assert obs["weight_layer"] == layer
            assert obs["weight_last"] == int(beat_idx == blocks - 1)
            assert obs["weights"] == expected_weight_beat(base, tx_starts, beat_idx)
            if w_ready:
                beat_idx += 1
                if beat_idx == blocks:
                    return tx_starts
    raise AssertionError("Timed out draining descriptor")


@cocotb.test()
async def test_end_to_end_staggered_ar_and_ping_pong(dut):
    """End-to-end 4-stack descriptors -> staggered AR / variable R -> ping-pong fill/drain."""
    rng = random.Random(10101)
    axi = FourStackAxiSlave(
        seed=20202,
        arready_probs=(0.80, 0.45, 0.65, 0.35),
        lat_ranges=((1, 3), (3, 8), (1, 11), (4, 9)),
        inter_beat_gap=2,
    )
    await reset_dut(dut, axi)

    # Descriptor list covers single-beat, odd lengths, >MAX_OUTSTANDING (20), and high 38-bit addr.
    descriptors = [
        (0x00_0000_1000, 8, 3),
        (0x12_3456_7800, 3, 17),
        (0x3F_FFFF_FF80, 20, 31),
        (0x00_0008_0040, 1, 0),
        (0x2A_AAAA_AA00, 5, 12),
        (0x07_0000_0004, 16, 9),
    ]

    # Deterministic staggered arready schedule for the opening cycles of descriptor 0.
    staggered_arready = deque([0b0001, 0b0000, 0b0110, 0b1000, 0b0010, 0b1101])

    issue_idx = 0
    draining: deque[tuple[int, int, int, list[int]]] = deque()
    beat_idx = 0
    ping_pong_observed = False
    both_banks_full_backpressure = False
    stagger_checked = False

    for _ in range(5000):
        if issue_idx < len(descriptors):
            d_base, d_blocks, d_layer = descriptors[issue_idx]
            d_valid = 1
        else:
            d_base, d_blocks, d_layer = 0, 1, 0
            d_valid = 0

        # Hold weight_ready=0 mid-drain on descriptor 0 until descriptor 1 is accepted into the
        # alternate bank so ping-pong overlap is guaranteed and directly checked.
        if draining and not ping_pong_observed and beat_idx == 1:
            w_ready = 0
        else:
            w_ready = 1 if rng.random() < 0.65 else 0

        ar_ovr = staggered_arready.popleft() if (issue_idx >= 1 and staggered_arready) else None

        obs = await step_cycle(
            dut,
            axi,
            desc_valid=d_valid,
            desc_base=d_base,
            desc_blocks=d_blocks,
            desc_layer=d_layer,
            weight_ready=w_ready,
            replay=0,
            arready_override=ar_ovr,
        )
        assert obs["fault"] == 0
        if ar_ovr == 0b0000 and obs["arvalid"]:
            assert obs["req_ready"] == 0
            stagger_checked = True

        if obs["weight_valid"]:
            assert draining, "weight_valid asserted with no active draining descriptor"
            act_base, act_blocks, act_layer, tx_starts = draining[0]
            assert obs["weight_layer"] == act_layer
            assert obs["weight_last"] == int(beat_idx == act_blocks - 1)
            assert obs["weights"] == expected_weight_beat(act_base, tx_starts, beat_idx)
        else:
            assert obs["weight_last"] == 0

        if d_valid and obs["desc_ready"]:
            tx_starts = axi.expect_descriptor(d_base, d_blocks)
            if obs["weight_valid"]:
                ping_pong_observed = True
            draining.append((d_base, d_blocks, d_layer, tx_starts))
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

    assert stagger_checked, "Expected staggered arready=0000 stall with active arvalid"
    assert ping_pong_observed, "Second descriptor was never accepted while first bank drained"
    assert both_banks_full_backpressure, "Expected desc_ready=0 while both banks were occupied"

    idle = await step_cycle(dut, axi, desc_valid=0, desc_blocks=1, weight_ready=1)
    assert idle["weight_valid"] == 0
    assert idle["desc_ready"] == 1
    assert idle["req_valid"] == 0
    assert idle["arvalid"] == 0
    assert idle["fault"] == 0

    for c in range(4):
        exp_ar = []
        for base, blocks, _ in descriptors:
            exp_ar.extend(local_araddr(a, PORTS) for a in expected_channel_addrs(base, blocks, c))
        assert axi.ar_history[c] == exp_ar


@cocotb.test()
async def test_bank_replay_zero_axi_arvalid(dut):
    """Bank replay (replay=1) emits bit-exact weights with 0 new AXI arvalid transactions."""
    rng = random.Random(30303)
    axi = FourStackAxiSlave(seed=40404)
    await reset_dut(dut, axi)

    base, blocks, layer = (0x05_1000_2000, 6, 21)

    launched = False
    tx_starts: list[int] | None = None
    for _ in range(400):
        obs = await step_cycle(
            dut,
            axi,
            desc_valid=0 if launched else 1,
            desc_base=base,
            desc_blocks=blocks,
            desc_layer=layer,
            weight_ready=0,
            replay=0,
        )
        assert obs["fault"] == 0
        if not launched and obs["desc_ready"]:
            launched = True
            tx_starts = axi.expect_descriptor(base, blocks)
        if obs["weight_valid"]:
            break
    else:
        raise AssertionError("Timed out waiting for bank fill before replay")

    assert launched and tx_starts is not None
    assert axi.inflight_r_beats() == [0, 0, 0, 0]
    ar_counts_after_fill = list(axi.ar_count)
    assert ar_counts_after_fill == [blocks] * 4

    # Drain 3 consecutive replays (replay=1 on weight_last), then final drain (replay=0).
    for pass_idx in range(4):
        want_replay = 1 if pass_idx < 3 else 0
        beat_idx = 0
        while beat_idx < blocks:
            w_ready = 1 if rng.random() < 0.6 else 0
            is_last = beat_idx == blocks - 1
            replay_in = want_replay if is_last else rng.randrange(2)
            obs = await step_cycle(
                dut,
                axi,
                desc_valid=0,
                desc_blocks=1,
                weight_ready=w_ready,
                replay=replay_in,
            )
            assert obs["arvalid"] == 0, f"Unexpected AXI arvalid during replay pass {pass_idx}"
            assert obs["req_valid"] == 0, f"Unexpected DMA req_valid during replay pass {pass_idx}"
            assert obs["fault"] == 0
            assert obs["weight_valid"] == 1
            assert obs["weight_layer"] == layer
            assert obs["weight_last"] == int(is_last)
            assert obs["weights"] == expected_weight_beat(base, tx_starts, beat_idx)
            if w_ready:
                beat_idx += 1

    assert axi.ar_count == ar_counts_after_fill

    # Bank freed after replay=0: verify idle and subsequent clean transfer.
    idle = await step_cycle(dut, axi, desc_valid=0, desc_blocks=1, weight_ready=1, replay=0)
    assert idle["weight_valid"] == 0
    assert idle["desc_ready"] == 1
    assert idle["arvalid"] == 0

    await launch_and_drain(dut, axi, rng, 0x19_8765_4320, 4, 5, ready_prob=0.7)


@cocotb.test()
async def test_axi_rresp_fault_and_mid_flight_reset_recovery(dut):
    """Verify rresp!=0 fault propagation on affected stack and mid-flight reset recovery."""
    rng = random.Random(50505)
    axi = FourStackAxiSlave(
        seed=60606,
        arready_probs=(0.8, 0.8, 0.8, 0.8),
        lat_ranges=((2, 4), (2, 4), (2, 4), (2, 4)),
        inter_beat_gap=1,
    )
    await reset_dut(dut, axi)

    # 1) Inject rresp=0b10 (SLVERR) on stack 2, tx_id=1, beat=2 -> fault[2] latches sticky.
    fault_stack = 2
    fault_tx = axi.ar_count[fault_stack] + 1
    fault_beat = 2
    axi.rresp_inject[(fault_stack, fault_tx, fault_beat)] = 0b10

    base, blocks, layer = (0x08_0000_1000, 4, 11)
    launched = False
    fault_seen = False
    beat_idx = 0
    for _ in range(400):
        obs = await step_cycle(
            dut,
            axi,
            desc_valid=0 if launched else 1,
            desc_base=base,
            desc_blocks=blocks,
            desc_layer=layer,
            weight_ready=1,
            replay=0,
        )
        if not launched and obs["desc_ready"]:
            launched = True
            axi.expect_descriptor(base, blocks)

        if fault_seen:
            assert obs["fault"] == (1 << fault_stack), (
                f"Expected sticky fault only on stack {fault_stack}, got {obs['fault']:#x}"
            )
        elif obs["fault"]:
            assert obs["fault"] == (1 << fault_stack)
            fault_seen = True

        if obs["weight_valid"]:
            beat_idx += 1
            if beat_idx == blocks:
                break
    else:
        raise AssertionError("Timed out waiting for faulted burst to finish")

    assert fault_seen, "AXI rresp!=0 did not propagate to fault output"

    # Reset clears sticky fault.
    await reset_dut(dut, axi, cycles=2)
    post_rst = await step_cycle(dut, axi, desc_valid=0, desc_blocks=1, weight_ready=1)
    assert post_rst["fault"] == 0
    assert post_rst["desc_ready"] == 1

    # 2) Mid-flight reset recovery: slow R latency so all 4 stacks have active AR/R traffic,
    #    plus an injected rresp=0b11 (DECERR) on stack 1 mid-flight before rst_n=0.
    axi.arready_probs = [1.0, 1.0, 1.0, 1.0]
    axi.lat_ranges = [(8, 12), (8, 12), (8, 12), (8, 12)]
    axi.inter_beat_gap = 1
    mid_fault_stack = 1
    mid_fault_tx = axi.ar_count[mid_fault_stack]
    axi.rresp_inject[(mid_fault_stack, mid_fault_tx, 0)] = 0b11

    obs = await step_cycle(
        dut,
        axi,
        desc_valid=1,
        desc_base=0x0A_0000_0000,
        desc_blocks=12,
        desc_layer=29,
    )
    assert obs["desc_ready"] == 1
    axi.expect_descriptor(0x0A_0000_0000, 12)

    # Wait until all 4 stacks have queued R beats and stack 1 has latched fault mid-flight.
    mid_fault_seen = False
    for _ in range(100):
        obs = await step_cycle(dut, axi, desc_valid=0, desc_blocks=1, weight_ready=1)
        if obs["fault"]:
            assert obs["fault"] == (1 << mid_fault_stack)
            mid_fault_seen = True
        if mid_fault_seen and all(cnt >= 8 for cnt in axi.inflight_r_beats()):
            break
    else:
        raise AssertionError(
            f"Expected mid-flight fault and active R queues, got fault_seen={mid_fault_seen}, "
            f"inflight={axi.inflight_r_beats()}"
        )

    # Assert rst_n=0 mid-flight, flush AXI slave model, and restore variable timing.
    await reset_dut(dut, axi, cycles=2)
    axi.arready_probs = [0.75, 0.50, 0.85, 0.40]
    axi.lat_ranges = [(1, 4), (2, 9), (1, 12), (3, 7)]
    axi.ar_history = [[] for _ in range(4)]

    idle = await step_cycle(dut, axi, desc_valid=0, desc_blocks=1, weight_ready=1)
    assert idle["desc_ready"] == 1
    assert idle["req_valid"] == 0
    assert idle["arvalid"] == 0
    assert idle["weight_valid"] == 0
    assert idle["fault"] == 0

    # Clean post-reset descriptor must complete bit-exact with zero stale data.
    clean_base, clean_blocks, clean_layer = (0x22_3344_5500, 7, 14)
    await launch_and_drain(dut, axi, rng, clean_base, clean_blocks, clean_layer, ready_prob=0.65)
    for c in range(4):
        exp_ar = [local_araddr(a, PORTS) for a in expected_channel_addrs(clean_base, clean_blocks, c)]
        assert axi.ar_history[c] == exp_ar


def test_grid_hbm_axi(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sim = os.getenv("SIM", "verilator")
    build_args = (
        ["-Wall", "-Wno-TIMESCALEMOD", "-Wno-SYNCASYNCNET", "-Wno-PINCONNECTEMPTY"]
        if sim == "verilator"
        else []
    )
    run_sim(
        tmp_path,
        "tb.test_grid_hbm_axi",
        "grid_hbm_axi_tb",
        sim=sim,
        sources=[
            root / "rtl/mem/weight_dma_burst.sv",
            root / "rtl/mem/grid_hbm_dma.sv",
            root / "rtl/mem/grid_axi_read.sv",
            root / "tb/grid_hbm_axi_tb.sv",
        ],
        timescale=("1ns", "1ps"),
        build_args=build_args,
    )
