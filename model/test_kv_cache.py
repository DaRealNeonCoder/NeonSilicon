"""Unit tests for model/kv_cache.py."""
from __future__ import annotations

from model.kv_cache import (
    FULL_DEPTH,
    NUM_LAYERS,
    WINDOW_SIZE,
    KVCacheRingModel,
    gpt_oss_20b_layer_is_sliding,
)


def test_layer_alternation():
    assert gpt_oss_20b_layer_is_sliding(0) is True
    assert gpt_oss_20b_layer_is_sliding(1) is False
    assert gpt_oss_20b_layer_is_sliding(22) is True
    assert gpt_oss_20b_layer_is_sliding(23) is False


def test_empty_and_reset():
    m = KVCacheRingModel()
    assert m.iter_read(0, True) == []
    assert m.iter_read(1, False) == []

    res = m.append(0, True)
    assert res.slot_idx == 0 and res.token_pos == 0 and res.evicted is False
    assert len(m.iter_read(0, True)) == 1

    m.clear_layer(0)
    assert m.iter_read(0, True) == []

    m.append(3, False)
    m.clear_all()
    for layer in range(NUM_LAYERS):
        assert m.iter_read(layer, gpt_oss_20b_layer_is_sliding(layer)) == []


def test_sliding_wrap_and_eviction():
    m = KVCacheRingModel()
    for t in range(WINDOW_SIZE):
        res = m.append(0, True)
        assert res.slot_idx == t
        assert res.token_pos == t
        assert res.evicted is False

    # Next 20 tokens evict oldest slots in ring order 0..19
    for k in range(20):
        res = m.append(0, True)
        assert res.slot_idx == k
        assert res.token_pos == WINDOW_SIZE + k
        assert res.evicted is True

    entries = m.iter_read(0, True)
    assert len(entries) == WINDOW_SIZE
    assert entries[0].is_first is True and entries[0].is_last is False
    assert entries[-1].is_first is False and entries[-1].is_last is True
    assert [e.token_pos for e in entries] == list(range(20, 20 + WINDOW_SIZE))
    assert [e.slot_idx for e in entries] == [(20 + i) % WINDOW_SIZE for i in range(WINDOW_SIZE)]


def test_full_attention_beyond_window():
    m = KVCacheRingModel()
    for t in range(300):
        res = m.append(1, False)
        assert res.slot_idx == t
        assert res.token_pos == t
        assert res.evicted is False

    entries = m.iter_read(1, False)
    assert len(entries) == 300
    assert [e.token_pos for e in entries] == list(range(300))
    assert [e.slot_idx for e in entries] == list(range(300))


def test_24_layer_decode_trace():
    m = KVCacheRingModel()
    for t in range(200):
        for layer in range(NUM_LAYERS):
            sliding = gpt_oss_20b_layer_is_sliding(layer)
            res = m.append(layer, sliding)
            assert res.token_pos == t
            assert res.evicted is (sliding and t >= WINDOW_SIZE)

    for layer in range(NUM_LAYERS):
        sliding = gpt_oss_20b_layer_is_sliding(layer)
        entries = m.iter_read(layer, sliding)
        if sliding:
            assert len(entries) == WINDOW_SIZE
            assert entries[0].token_pos == 200 - WINDOW_SIZE
            assert entries[-1].token_pos == 199
        else:
            assert len(entries) == 200
            assert entries[0].token_pos == 0
            assert entries[-1].token_pos == 199
