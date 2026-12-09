"""Bit-exact golden model for rtl/attn/kv_cache_ring.sv.

Models the 24-layer KV cache ring-buffer address/pointer controller for
gpt-oss-20b's alternating 128-token sliding-window and full-attention layers.
"""
from __future__ import annotations

from dataclasses import dataclass

NUM_LAYERS = 24
WINDOW_SIZE = 128
FULL_DEPTH = 4096


def gpt_oss_20b_layer_is_sliding(layer_id: int) -> bool:
    """gpt-oss-20b alternates sliding_attention (even layers) and full_attention (odd layers)."""
    if not (0 <= layer_id < NUM_LAYERS):
        raise ValueError(f"layer_id out of range: {layer_id}")
    return (layer_id % 2) == 0


@dataclass(frozen=True)
class KVAppendResult:
    layer_id: int
    slot_idx: int
    token_pos: int
    evicted: bool


@dataclass(frozen=True)
class KVIterEntry:
    layer_id: int
    slot_idx: int
    token_pos: int
    is_first: bool
    is_last: bool


class KVCacheRingModel:
    """Bit-exact reference for kv_cache_ring."""

    def __init__(
        self,
        num_layers: int = NUM_LAYERS,
        window_size: int = WINDOW_SIZE,
        full_depth: int = FULL_DEPTH,
    ) -> None:
        self.num_layers = num_layers
        self.window_size = window_size
        self.full_depth = full_depth
        self.wr_ptr = [0] * num_layers
        self.count = [0] * num_layers
        self.total_len = [0] * num_layers

    def clear_all(self) -> None:
        for i in range(self.num_layers):
            self.wr_ptr[i] = 0
            self.count[i] = 0
            self.total_len[i] = 0

    def clear_layer(self, layer_id: int) -> None:
        if 0 <= layer_id < self.num_layers:
            self.wr_ptr[layer_id] = 0
            self.count[layer_id] = 0
            self.total_len[layer_id] = 0

    def append(self, layer_id: int, sliding_en: bool) -> KVAppendResult:
        if not (0 <= layer_id < self.num_layers):
            raise ValueError(f"layer_id out of range: {layer_id}")
        depth = self.window_size if sliding_en else self.full_depth
        mask = depth - 1
        slot_idx = self.wr_ptr[layer_id] & mask
        evicted = self.count[layer_id] >= depth
        token_pos = self.total_len[layer_id] & 0xFFFF

        self.wr_ptr[layer_id] = (slot_idx + 1) & mask
        if self.count[layer_id] < depth:
            self.count[layer_id] += 1
        self.total_len[layer_id] = (self.total_len[layer_id] + 1) & 0xFFFF

        return KVAppendResult(
            layer_id=layer_id,
            slot_idx=slot_idx,
            token_pos=token_pos,
            evicted=evicted,
        )

    def iter_read(self, layer_id: int, sliding_en: bool) -> list[KVIterEntry]:
        if not (0 <= layer_id < self.num_layers):
            raise ValueError(f"layer_id out of range: {layer_id}")
        cnt = self.count[layer_id]
        if cnt == 0:
            return []

        depth = self.window_size if sliding_en else self.full_depth
        mask = depth - 1
        if cnt == depth:
            cur_slot = self.wr_ptr[layer_id] & mask
        else:
            cur_slot = 0
        cur_pos = (self.total_len[layer_id] - cnt) & 0xFFFF

        entries: list[KVIterEntry] = []
        for idx in range(cnt):
            entries.append(
                KVIterEntry(
                    layer_id=layer_id,
                    slot_idx=cur_slot,
                    token_pos=cur_pos,
                    is_first=(idx == 0),
                    is_last=(idx == cnt - 1),
                )
            )
            cur_slot = (cur_slot + 1) & mask
            cur_pos = (cur_pos + 1) & 0xFFFF
        return entries
