"""Unit tests for the grid_hbm_dma bit-exact golden model."""

import pytest

from model.grid_hbm_dma import (
    ADDR_WIDTH,
    GridHbmDmaModel,
    channel_addresses,
    channel_width,
    expected_beats,
)


def make_tagged_mem(w: int, log: list[int] | None = None):
    """Return a deterministic memory function that optionally logs read addresses."""
    mask = (1 << w) - 1

    def read(addr: int) -> int:
        if log is not None:
            log.append(addr)
        # Mix address bits across low and high lanes of the W-bit channel word.
        return ((addr * 0x10001 + 0x5A) ^ (addr << (w - 38))) & mask

    return read


def test_address_striping_and_38bit_wrap():
    w = channel_width(rows=16)
    assert w == 544
    chan_bytes = w // 8
    assert chan_bytes == 68
    stride = 4 * chan_bytes
    assert stride == 272

    base = (1 << ADDR_WIDTH) - 100
    addrs = channel_addresses(base, desc_blocks=2, rows=16, groups=1)
    mod = 1 << ADDR_WIDTH
    assert addrs == [
        [(base + c * 68 + i * 272) % mod for i in range(2)]
        for c in range(4)
    ]
    # Verify wrap crossed 2^38 between channel 1 and channel 2 on beat 0.
    assert addrs[1][0] == mod - 32
    assert addrs[2][0] == 36

    mem = {(base + c * 68 + i * 272) % mod: (1 << w) + (c * 16 + i + 1)
           for c in range(4) for i in range(2)}
    beats = expected_beats(mem.__getitem__, base, desc_blocks=2, rows=16, groups=1)
    assert len(beats) == 2
    for i in range(2):
        for c in range(4):
            lane = (beats[i] >> (c * w)) & ((1 << w) - 1)
            assert lane == c * 16 + i + 1


def test_expected_beats_multi_group_and_rows():
    w = channel_width(rows=32)
    assert w == 1088
    reads: list[int] = []
    mem = make_tagged_mem(w, reads)
    beats = expected_beats(mem, desc_base=0x1000, desc_blocks=3, rows=32, groups=4)
    assert len(beats) == 12
    assert len(reads) == 4 * 12

    stride = 4 * (w // 8)
    for c in range(4):
        expected_c = [(0x1000 + c * (w // 8) + i * stride) for i in range(12)]
        assert reads[c * 12 : (c + 1) * 12] == expected_c


def test_channel_completion_ordering():
    dma = GridHbmDmaModel(rows=16, groups=1)
    mem = make_tagged_mem(dma.w)

    assert dma.accept_desc(True, 0x400, desc_blocks=2, desc_layer=9, mem_fn=mem, complete=False)
    assert dma.busy is True
    assert dma.desc_ready(2) is False
    assert dma.weight_valid is False

    for ch in (2, 0, 3):
        dma.complete_channel(ch)
        assert dma.busy is True
        assert dma.full == [False, False]
        assert dma.fill == 0
        assert dma.weight_valid is False

    dma.complete_channel(1)
    assert dma.busy is False
    assert dma.full == [True, False]
    assert dma.fill == 1
    assert dma.drain == 0
    assert dma.weight_valid is True
    assert dma.weight_layer == 9
    assert dma.desc_ready(1) is True


def test_ping_pong_double_buffering():
    dma = GridHbmDmaModel(rows=16, groups=1)
    mem = make_tagged_mem(dma.w)

    # Descriptor 0 fills bank 0 with 3 beats, layer 4.
    assert dma.accept_desc(True, 0x0000, desc_blocks=3, desc_layer=4, mem_fn=mem)
    assert dma.full == [True, False]
    assert dma.fill == 1
    assert dma.drain == 0

    # Backpressured consumer holds bank 0 at beat 0; descriptor 1 fills bank 1.
    stalled = dma.drain_beat(weight_ready=False)
    assert stalled.valid is True
    assert stalled.layer == 4
    assert stalled.last is False
    assert dma.index == 0

    assert dma.accept_desc(True, 0x2000, desc_blocks=2, desc_layer=11, mem_fn=mem)
    assert dma.full == [True, True]
    assert dma.fill == 0
    assert dma.drain == 0

    # Both banks full -> third descriptor must be rejected without fetching.
    fetches_before = dma.fetch_count
    assert dma.desc_ready(1) is False
    assert dma.accept_desc(True, 0x4000, desc_blocks=1, desc_layer=12, mem_fn=mem) is False
    assert dma.fetch_count == fetches_before

    # Drain bank 0 completely.
    exp0 = expected_beats(mem, 0x0000, desc_blocks=3)
    got0 = []
    for i in range(3):
        out = dma.drain_beat(weight_ready=True, replay=False)
        assert out.valid is True
        assert out.layer == 4
        assert out.last is (i == 2)
        got0.append(out.weights)
    assert got0 == exp0

    # Bank 0 freed, drain toggled to bank 1, fill bank 0 now ready for descriptor 2.
    assert dma.full == [False, True]
    assert dma.drain == 1
    assert dma.fill == 0
    assert dma.index == 0
    assert dma.desc_ready(1) is True
    assert dma.weight_valid is True
    assert dma.weight_layer == 11

    # Overlap descriptor 2 fill into bank 0 while draining bank 1.
    assert dma.accept_desc(True, 0x4000, desc_blocks=4, desc_layer=21, mem_fn=mem)
    assert dma.full == [True, True]

    exp1 = expected_beats(mem, 0x2000, desc_blocks=2)
    got1 = []
    for i in range(2):
        out = dma.drain_beat(weight_ready=True, replay=False)
        assert out.valid is True
        assert out.layer == 11
        assert out.last is (i == 1)
        got1.append(out.weights)
    assert got1 == exp1

    assert dma.full == [True, False]
    assert dma.drain == 0
    assert dma.weight_layer == 21


def test_replay_without_refetching():
    reads: list[int] = []
    dma = GridHbmDmaModel(rows=16, groups=1)
    mem = make_tagged_mem(dma.w, reads)

    assert dma.accept_desc(True, 0x8000, desc_blocks=3, desc_layer=17, mem_fn=mem)
    assert dma.accept_desc(True, 0xC000, desc_blocks=2, desc_layer=18, mem_fn=mem)
    assert dma.full == [True, True]
    initial_reads = len(reads)
    assert initial_reads == 4 * (3 + 2)
    assert dma.fetch_count == initial_reads

    exp = expected_beats(make_tagged_mem(dma.w), 0x8000, desc_blocks=3)

    # Replay bank 0 twice (3 passes total) before retiring it.
    for pass_idx in range(3):
        is_replay = pass_idx < 2
        collected = []
        for beat_idx in range(3):
            # replay only takes effect on weight_last; setting False earlier is ignored,
            # and setting True on non-last beats is also benign.
            out = dma.drain_beat(weight_ready=True, replay=is_replay)
            assert out.valid is True
            assert out.layer == 17
            assert out.last is (beat_idx == 2)
            collected.append(out.weights)
        assert collected == exp
        # No new HBM requests may be issued during replay.
        assert len(reads) == initial_reads
        assert dma.fetch_count == initial_reads
        if is_replay:
            assert dma.full == [True, True]
            assert dma.drain == 0
            assert dma.index == 0
            assert dma.desc_ready(1) is False

    # Final pass with replay=False frees bank 0 and advances to bank 1.
    assert dma.full == [False, True]
    assert dma.drain == 1
    assert dma.weight_layer == 18
    assert dma.desc_ready(1) is True


@pytest.mark.parametrize("bad_blocks", [-1, 0, 257, 511])
def test_invalid_desc_blocks_rejected(bad_blocks):
    reads: list[int] = []
    dma = GridHbmDmaModel(rows=16, groups=1)
    mem = make_tagged_mem(dma.w, reads)

    assert dma.desc_ready(bad_blocks) is False
    assert dma.accept_desc(True, 0x100, desc_blocks=bad_blocks, desc_layer=1, mem_fn=mem) is False
    assert dma.busy is False
    assert dma.full == [False, False]
    assert reads == []

    pre = dma.step(
        rst_n=True,
        desc_valid=True,
        desc_base=0x100,
        desc_blocks=bad_blocks,
        desc_layer=1,
        mem_fn=mem,
    )
    assert pre.desc_ready is False
    assert dma.busy is False
    assert reads == []

    with pytest.raises(ValueError):
        expected_beats(mem, 0x100, bad_blocks)


def test_boundary_desc_blocks_1_and_256():
    dma = GridHbmDmaModel(rows=16, groups=1)
    mem = make_tagged_mem(dma.w)

    assert dma.desc_ready(1) is True
    assert dma.desc_ready(256) is True

    assert dma.accept_desc(True, 0x0, desc_blocks=1, desc_layer=0, mem_fn=mem)
    out = dma.drain_beat(weight_ready=True, replay=False)
    assert (out.valid, out.last) == (True, True)
    assert out.weights == expected_beats(mem, 0x0, 1)[0]

    assert dma.accept_desc(True, 0x10000, desc_blocks=256, desc_layer=31, mem_fn=mem)
    exp256 = expected_beats(mem, 0x10000, 256)
    got256 = []
    for i in range(256):
        beat = dma.drain_beat(weight_ready=True, replay=False)
        assert beat.valid is True
        assert beat.layer == 31
        assert beat.last is (i == 255)
        got256.append(beat.weights)
    assert got256 == exp256
    assert dma.weight_valid is False


def test_reset_clears_inflight_and_buffered_banks():
    dma = GridHbmDmaModel(rows=16, groups=1)
    mem = make_tagged_mem(dma.w)

    # Fill bank 0, start filling bank 1 partially, and advance drain index to 1.
    assert dma.accept_desc(True, 0x1000, desc_blocks=3, desc_layer=5, mem_fn=mem)
    dma.drain_beat(weight_ready=True, replay=False)
    assert dma.index == 1
    assert dma.accept_desc(True, 0x2000, desc_blocks=2, desc_layer=6, mem_fn=mem, complete=False)
    dma.complete_channel(0)
    assert dma.busy is True

    # Synchronous reset via step(rst_n=False).
    rst_out = dma.step(rst_n=False, desc_valid=True, desc_base=0x3000, desc_blocks=1, desc_layer=7, mem_fn=mem)
    assert rst_out.desc_ready is False
    assert dma.full == [False, False]
    assert dma.fill == 0
    assert dma.drain == 0
    assert dma.busy is False
    assert dma.index == 0
    assert dma.completed == 0
    assert dma.weight_valid is False
    assert dma.desc_ready(1) is True

    # Verify fresh operation after reset starts cleanly at bank 0.
    launch = dma.step(
        rst_n=True,
        desc_valid=True,
        desc_base=0x5000,
        desc_blocks=2,
        desc_layer=2,
        mem_fn=mem,
    )
    assert launch.desc_ready is True
    assert launch.weight_valid is False
    assert dma.busy is True

    # Complete all channels on the next cycle and verify bank 0 drains cleanly.
    mid = dma.step(rst_n=True, complete_mask=0xF, weight_ready=False)
    assert mid.desc_ready is False
    assert mid.weight_valid is False
    assert dma.full == [True, False]
    assert dma.fill == 1
    assert dma.drain == 0

    exp = expected_beats(mem, 0x5000, desc_blocks=2)
    b0 = dma.step(rst_n=True, weight_ready=True, replay=False)
    b1 = dma.step(rst_n=True, weight_ready=True, replay=False)
    assert (b0.weight_valid, b0.weight_last, b0.weight_layer, b0.weights) == (True, False, 2, exp[0])
    assert (b1.weight_valid, b1.weight_last, b1.weight_layer, b1.weights) == (True, True, 2, exp[1])
    assert dma.weight_valid is False
