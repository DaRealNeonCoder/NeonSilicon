"""Unit tests for the GridKvSram Python golden model."""

import random

import pytest

from model.grid_kv_sram import GridKvSram

HEAD_MASK = (1 << 512) - 1


def make_kv_payload(head_keys: list[int], head_values: list[int]) -> tuple[int, int, int]:
    """Pack eight 512-bit (key, value) head pairs into (kv_out, keys, values)."""
    keys = sum((head_keys[b] & HEAD_MASK) << (512 * b) for b in range(8))
    values = sum((head_values[b] & HEAD_MASK) << (512 * b) for b in range(8))
    kv_out = (values << 4096) | keys
    return kv_out, keys, values


def test_write_then_read_all_heads():
    rng = random.Random(101)
    model = GridKvSram()
    assert model.engines == 16
    assert model.pages == 8192
    assert model.depth == (8192 + 128 * 8) * 12 * 16
    assert model.ew == 4
    assert model.aw == 21

    # Include low, mid, and high-bit offsets (with ignored low 10 and high >30 bits).
    offsets = [
        0x00_0000_0000,
        0x00_0001_5400 | 0x3FF,
        ((model.depth - 1) << 10) | (0x7F << 31) | 0x2A5,
    ]
    records = []
    for off in offsets:
        hk = [rng.getrandbits(512) for _ in range(8)]
        hv = [rng.getrandbits(512) for _ in range(8)]
        records.append((off, *make_kv_payload(hk, hv), hk, hv))

    # Write each entry using the 1-cycle lookup pipeline (overlapped store -> next store).
    for idx, (off, kv_out, _, _, _, _) in enumerate(records):
        # Cycle A: submit store lookup_valid; if idx > 0, previous store hits on this cycle.
        prev_hit = 1 if idx > 0 else 0
        prev_off = records[idx - 1][0] if idx > 0 else 0
        out = model.step(
            rst_n=1,
            lookup_valid=1,
            store=1,
            engine=idx,
            kv_out=kv_out,
            lookup_hit=prev_hit,
            kv_byte_offset=prev_off,
        )
        assert out.lookup_stall == 0
        assert out.valid == (0,) * 16

    # Final store hit overlaps with first read lookup_valid.
    out = model.step(
        rst_n=1,
        lookup_valid=1,
        store=0,
        engine=7,
        lookup_hit=1,
        kv_byte_offset=records[-1][0],
    )
    assert out.lookup_stall == 0
    assert out.valid == (0,) * 16

    # First read hits; overlap with a miss (lookup_hit=0) test check after draining.
    for idx, (off, _, exp_keys, exp_values, hk, hv) in enumerate(records):
        next_valid = 1 if idx + 1 < len(records) else 0
        next_eng = (7 + idx + 1) % 16
        # Cycle where read `idx` hits:
        out = model.step(
            rst_n=1,
            lookup_valid=next_valid,
            store=0,
            engine=next_eng,
            lookup_hit=1,
            kv_byte_offset=off,
        )
        assert out.lookup_stall == 0

        # Next cycle: read `idx` is pending for engine (7 + idx) % 16; consume it while next read hits.
        owner = (7 + idx) % 16
        ready = [0xFF if e == owner else 0x00 for e in range(16)]
        obs = model.step(rst_n=1, ready=ready) if next_valid == 0 else None
        if obs is not None:
            assert obs.lookup_stall == 0
            assert obs.valid[owner] == 0xFF
            assert all(obs.valid[e] == 0x00 for e in range(16) if e != owner)
            assert obs.keys == exp_keys
            assert obs.values == exp_values
            for b in range(8):
                assert ((obs.keys >> (512 * b)) & HEAD_MASK) == hk[b]
                assert ((obs.values >> (512 * b)) & HEAD_MASK) == hv[b]
        else:
            # Verify state directly before consuming on the next loop iteration's hit,
            # or consume explicitly before issuing the next hit.
            assert model.valid[owner] == 0xFF
            assert all(model.valid[e] == 0x00 for e in range(16) if e != owner)
            assert model.keys == exp_keys
            assert model.values == exp_values
            for b in range(8):
                assert ((model.keys >> (512 * b)) & HEAD_MASK) == hk[b]
                assert ((model.values >> (512 * b)) & HEAD_MASK) == hv[b]
            # Consume `owner` on idle cycle so next iteration starts clean.
            consumed = model.step(rst_n=1, ready=ready)
            assert consumed.valid[owner] == 0xFF
            assert model.valid == (0,) * 16

    # Lookup miss (lookup_hit=0) must not assert pending or valid.
    model.step(rst_n=1, lookup_valid=1, store=0, engine=2)
    miss = model.step(rst_n=1, lookup_hit=0, kv_byte_offset=records[0][0])
    assert miss.lookup_stall == 0
    assert model.valid == (0,) * 16


@pytest.mark.parametrize("owner", [0, 5, 15])
def test_engine_kv_isolation_and_partial_ready(owner):
    rng = random.Random(202 + owner)
    model = GridKvSram(engines=16, pages=4)
    kv_out, exp_keys, exp_values = make_kv_payload(
        [rng.getrandbits(512) for _ in range(8)],
        [rng.getrandbits(512) for _ in range(8)],
    )
    offset = 0x10_0400

    # Store then read for `owner`.
    model.step(rst_n=1, lookup_valid=1, store=1, engine=owner, kv_out=kv_out)
    model.step(rst_n=1, lookup_valid=1, store=0, engine=owner, lookup_hit=1, kv_byte_offset=offset)
    model.step(rst_n=1, lookup_hit=1, kv_byte_offset=offset)

    # All non-owner engines ready=0xFF and owner ready=partial must NOT consume.
    for partial in (0x00, 0x01, 0x7F, 0xFE):
        ready = [partial if e == owner else 0xFF for e in range(16)]
        out = model.step(rst_n=1, ready=ready)
        assert out.lookup_stall == 0
        assert out.valid[owner] == 0xFF
        assert all(out.valid[e] == 0x00 for e in range(16) if e != owner)
        assert out.keys == exp_keys
        assert out.values == exp_values
        assert model.pending is True

    # Full ready[owner] == 0xFF consumes on this posedge.
    ready = [0xFF if e == owner else 0x00 for e in range(16)]
    out = model.step(rst_n=1, ready=ready)
    assert out.valid[owner] == 0xFF
    assert model.pending is False
    assert model.valid == (0,) * 16


def test_lookup_stall_and_same_cycle_consume():
    rng = random.Random(303)
    model = GridKvSram(engines=16, pages=4)

    off0, off1, off2 = 0x0400, 0x0800, 0x0C00
    kv0, k0, v0 = make_kv_payload([rng.getrandbits(512) for _ in range(8)],
                                [rng.getrandbits(512) for _ in range(8)])
    kv1, k1, v1 = make_kv_payload([rng.getrandbits(512) for _ in range(8)],
                                [rng.getrandbits(512) for _ in range(8)])
    kv2, k2, v2 = make_kv_payload([rng.getrandbits(512) for _ in range(8)],
                                [rng.getrandbits(512) for _ in range(8)])

    # Populate off0 and off1.
    model.step(rst_n=1, lookup_valid=1, store=1, engine=0, kv_out=kv0)
    model.step(rst_n=1, lookup_valid=1, store=1, engine=1, kv_out=kv1, lookup_hit=1, kv_byte_offset=off0)
    # Last store hit overlaps with read 0 (engine 3).
    model.step(rst_n=1, lookup_valid=1, store=0, engine=3, lookup_hit=1, kv_byte_offset=off1)
    # Read 0 hits while read 1 (engine 11) enters pipeline.
    model.step(rst_n=1, lookup_valid=1, store=0, engine=11, lookup_hit=1, kv_byte_offset=off0)

    # Now read 0 is pending on owner=3, and read 1 is hitting!
    # With ready[3] == 0xFE (partial) and all others 0xFF, lookup_stall must assert
    # and hold off read 1 as well as a waiting store (kv2) at lookup_valid.
    for _ in range(3):
        ready = [0xFE if e == 3 else 0xFF for e in range(16)]
        stalled = model.step(
            rst_n=1,
            lookup_valid=1,
            store=1,
            engine=9,
            kv_out=kv2,
            lookup_hit=1,
            kv_byte_offset=off1,
            ready=ready,
        )
        assert stalled.lookup_stall == 1
        assert stalled.valid[3] == 0xFF
        assert all(stalled.valid[e] == 0x00 for e in range(16) if e != 3)
        assert stalled.keys == k0
        assert stalled.values == v0
        assert model.owner == 3
        assert model.wr is False
        assert model.dest == 11

    # Same-cycle consume (ready[3]=0xFF) + read 1 hit (lookup_hit=1): !lookup_stall!
    # Also latches the waiting store (kv2) into the lookup pipeline on this edge.
    handoff = model.step(
        rst_n=1,
        lookup_valid=1,
        store=1,
        engine=9,
        kv_out=kv2,
        lookup_hit=1,
        kv_byte_offset=off1,
        ready=0xFF << (8 * 3),
    )
    assert handoff.lookup_stall == 0
    assert handoff.valid[3] == 0xFF
    assert handoff.keys == k0
    assert handoff.values == v0

    # Zero-bubble transition: next cycle immediately presents read 1 to engine 11!
    after = model.step(
        rst_n=1,
        lookup_valid=1,
        store=0,
        engine=6,
        lookup_hit=1,
        kv_byte_offset=off2,
        ready=0xFF << (8 * 11),
    )
    assert after.lookup_stall == 0
    assert after.valid[11] == 0xFF
    assert all(after.valid[e] == 0x00 for e in range(16) if e != 11)
    assert after.keys == k1
    assert after.values == v1

    # And the store of kv2 at off2 completed cleanly so engine 6 reads kv2 next.
    r2 = model.step(rst_n=1, lookup_hit=1, kv_byte_offset=off2)
    assert r2.valid == (0,) * 16
    out2 = model.step(rst_n=1, ready=0xFF << (8 * 6))
    assert out2.valid[6] == 0xFF
    assert out2.keys == k2
    assert out2.values == v2


def test_reset_clears_pending():
    rng = random.Random(404)
    model = GridKvSram(engines=8, pages=2)
    kv, k_exp, v_exp = make_kv_payload([rng.getrandbits(512) for _ in range(8)],
                                      [rng.getrandbits(512) for _ in range(8)])

    model.step(rst_n=1, lookup_valid=1, store=1, engine=2, kv_out=kv)
    model.step(rst_n=1, lookup_valid=1, store=0, engine=4, lookup_hit=1, kv_byte_offset=0x1400)
    model.step(rst_n=1, lookup_hit=1, kv_byte_offset=0x1400)
    assert model.pending is True
    assert model.valid[4] == 0xFF

    # Direct reset() clears pending.
    model.reset()
    assert model.pending is False
    assert model.valid == (0,) * 8

    # Re-read and then reset via rst_n=0 during a stalled second read.
    model.step(rst_n=1, lookup_valid=1, store=0, engine=5)
    model.step(rst_n=1, lookup_valid=1, store=0, engine=6, lookup_hit=1, kv_byte_offset=0x1400)
    pre_rst = model.step(
        rst_n=0,
        lookup_hit=1,
        kv_byte_offset=0x1400,
        ready=0xFE << (8 * 5),
    )
    assert pre_rst.lookup_stall == 1
    assert pre_rst.valid[5] == 0xFF
    assert pre_rst.keys == k_exp
    assert pre_rst.values == v_exp

    post_rst = model.step(rst_n=1)
    assert post_rst.lookup_stall == 0
    assert post_rst.valid == (0,) * 8
    assert model.pending is False
