"""Bit-exact golden model for rtl/mem/grid_hbm_dma.sv.

Models the 4-channel strided HBM weight reader with ping-pong double-buffered
banks and zero-refetch token-group replay.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from model.weight_dma_burst import burst_reads

ADDR_WIDTH = 38
ADDR_MASK = (1 << ADDR_WIDTH) - 1
CHANNELS = 4
MIN_BLOCKS = 1
MAX_BLOCKS = 256


class WeightBeat(NamedTuple):
    valid: bool
    last: bool
    layer: int
    weights: int


class DmaOutputs(NamedTuple):
    desc_ready: bool
    weight_valid: bool
    weight_last: bool
    weight_layer: int
    weights: int


def channel_width(rows: int = 16) -> int:
    """Return the per-channel beat width W in bits for a given row count."""
    if rows < 1:
        raise ValueError(f"rows must be positive, got {rows}")
    return rows * 136 // CHANNELS


def channel_addresses(
    desc_base: int,
    desc_blocks: int,
    rows: int = 16,
    groups: int = 1,
) -> list[list[int]]:
    """Return per-channel 38-bit HBM beat addresses for a descriptor."""
    if groups < 1:
        raise ValueError(f"groups must be positive, got {groups}")
    if not MIN_BLOCKS <= desc_blocks <= MAX_BLOCKS:
        raise ValueError(f"desc_blocks must be in 1..256, got {desc_blocks}")

    w = channel_width(rows)
    chan_bytes = w // 8
    stride = CHANNELS * chan_bytes
    beats = desc_blocks * groups
    return [
        [((desc_base + c * chan_bytes) + i * stride) & ADDR_MASK for i in range(beats)]
        for c in range(CHANNELS)
    ]


def expected_beats(
    mem_fn: Callable[[int], int],
    desc_base: int,
    desc_blocks: int,
    rows: int = 16,
    groups: int = 1,
) -> list[int]:
    """Return the list of expected 4*W-bit packed weight words for a descriptor."""
    if groups < 1:
        raise ValueError(f"groups must be positive, got {groups}")
    if not MIN_BLOCKS <= desc_blocks <= MAX_BLOCKS:
        raise ValueError(f"desc_blocks must be in 1..256, got {desc_blocks}")

    w = channel_width(rows)
    chan_bytes = w // 8
    stride = CHANNELS * chan_bytes
    beats = desc_blocks * groups
    chan_mask = (1 << w) - 1

    per_channel = [
        burst_reads(
            mem_fn,
            (desc_base + c * chan_bytes) & ADDR_MASK,
            beats,
            stride,
            addr_width=ADDR_WIDTH,
            data_width=w,
        )
        for c in range(CHANNELS)
    ]

    packed: list[int] = []
    for i in range(beats):
        word = 0
        for c in range(CHANNELS):
            word |= (per_channel[c][i].data & chan_mask) << (c * w)
        packed.append(word)
    return packed


class GridHbmDmaModel:
    """Bit-exact ping-pong DMA golden model matching rtl/mem/grid_hbm_dma.sv."""

    def __init__(
        self,
        rows: int = 16,
        groups: int = 1,
        mem_fn: Callable[[int], int] | None = None,
    ) -> None:
        if groups < 1:
            raise ValueError(f"groups must be positive, got {groups}")
        self.rows = rows
        self.groups = groups
        self.w = channel_width(rows)
        self.chan_bytes = self.w // 8
        self.stride = CHANNELS * self.chan_bytes
        self.b = 8 if groups == 1 else 10
        self.mem_fn = mem_fn
        self.reset()

    def reset(self) -> None:
        """Reset all control registers and clear bank occupancy."""
        depth = 1 << self.b
        self.full = [False, False]
        self.fill = 0
        self.drain = 0
        self.busy = False
        self.index = 0
        self.completed = 0
        self.last = [0, 0]
        self.layer = [0, 0]
        self.banks = [[[0] * depth for _ in range(CHANNELS)] for _ in range(2)]
        self.pending_addrs: list[list[int]] = [[] for _ in range(CHANNELS)]
        self.fetch_count = 0

    def desc_ready(self, desc_blocks: int = 1) -> bool:
        """Return whether a descriptor with desc_blocks can be accepted."""
        return (
            not self.busy
            and not self.full[self.fill]
            and MIN_BLOCKS <= desc_blocks <= MAX_BLOCKS
        )

    @property
    def weight_valid(self) -> bool:
        return self.full[self.drain]

    @property
    def weight_layer(self) -> int:
        return self.layer[self.drain]

    @property
    def weight_last(self) -> bool:
        return self.weight_valid and self.index == self.last[self.drain]

    @property
    def weights(self) -> int:
        chan_mask = (1 << self.w) - 1
        bank = self.banks[self.drain]
        idx = self.index
        word = 0
        for c in range(CHANNELS):
            word |= (bank[c][idx] & chan_mask) << (c * self.w)
        return word

    def _start_fill(
        self,
        desc_base: int,
        desc_blocks: int,
        desc_layer: int,
        mem_fn: Callable[[int], int],
    ) -> None:
        beats = (desc_blocks * self.groups) & ((1 << (self.b + 1)) - 1)
        self.busy = True
        self.completed = 0
        self.last[self.fill] = (beats - 1) & ((1 << self.b) - 1)
        self.layer[self.fill] = desc_layer & 0x1F

        bank = self.banks[self.fill]
        for c in range(CHANNELS):
            ch_beats = burst_reads(
                mem_fn,
                (desc_base + c * self.chan_bytes) & ADDR_MASK,
                beats,
                self.stride,
                addr_width=ADDR_WIDTH,
                data_width=self.w,
            )
            self.pending_addrs[c] = [beat.addr for beat in ch_beats]
            for i, beat in enumerate(ch_beats):
                bank[c][i] = beat.data
            self.fetch_count += beats

    def complete_channels(self, mask: int) -> None:
        """Mark channels in bitmask (bits 0..3) complete for the active fill."""
        if not self.busy:
            return
        self.completed |= mask & 0xF
        if self.completed == 0xF:
            self.full[self.fill] = True
            self.fill ^= 1
            self.busy = False

    def complete_channel(self, channel: int) -> None:
        """Mark a single channel (0..3) complete for the active fill."""
        if not 0 <= channel < CHANNELS:
            raise ValueError(f"channel must be in 0..3, got {channel}")
        self.complete_channels(1 << channel)

    def accept_desc(
        self,
        desc_valid: bool,
        desc_base: int,
        desc_blocks: int,
        desc_layer: int = 0,
        mem_fn: Callable[[int], int] | None = None,
        *,
        complete: bool = True,
    ) -> bool:
        """Attempt to accept a descriptor; return True if launched."""
        if not (desc_valid and self.desc_ready(desc_blocks)):
            return False
        reader = mem_fn if mem_fn is not None else self.mem_fn
        if reader is None:
            raise ValueError("mem_fn must be provided to fetch descriptor beats")
        self._start_fill(desc_base, desc_blocks, desc_layer, reader)
        if complete:
            self.complete_channels(0xF)
        return True

    def drain_beat(self, weight_ready: bool, replay: bool = False) -> WeightBeat:
        """Sample current drain outputs, then advance drain state if handshaken."""
        beat = WeightBeat(
            valid=self.weight_valid,
            last=self.weight_last,
            layer=self.weight_layer,
            weights=self.weights,
        )
        if self.weight_valid and weight_ready:
            if self.weight_last:
                self.index = 0
                if not replay:
                    self.full[self.drain] = False
                    self.drain ^= 1
            else:
                self.index = (self.index + 1) & ((1 << self.b) - 1)
        return beat

    def step(
        self,
        rst_n: bool,
        desc_valid: bool = False,
        desc_base: int = 0,
        desc_blocks: int = 0,
        desc_layer: int = 0,
        mem_fn: Callable[[int], int] | None = None,
        complete_mask: int = 0xF,
        weight_ready: bool = False,
        replay: bool = False,
    ) -> DmaOutputs:
        """Sample pre-edge outputs, then advance fill/drain state for one cycle."""
        ready_now = rst_n and self.desc_ready(desc_blocks)
        outputs = DmaOutputs(
            desc_ready=ready_now,
            weight_valid=self.weight_valid,
            weight_last=self.weight_last,
            weight_layer=self.weight_layer,
            weights=self.weights,
        )

        if not rst_n:
            self.reset()
            return outputs

        if desc_valid and ready_now:
            reader = mem_fn if mem_fn is not None else self.mem_fn
            if reader is None:
                raise ValueError("mem_fn must be provided to fetch descriptor beats")
            self._start_fill(desc_base, desc_blocks, desc_layer, reader)
        elif self.busy:
            self.complete_channels(complete_mask)

        self.drain_beat(weight_ready=weight_ready, replay=replay)
        return outputs
