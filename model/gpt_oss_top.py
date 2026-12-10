"""Golden model for gpt_oss_top: top-level control + datapath orchestration.

Mirrors rtl/top/gpt_oss_top.sv:
  - Multi-layer token-pass sequencing (IDLE -> LAYER_START -> RMSNORM_ATTN ->
    QKV_PROJ -> ROPE -> KV_UPDATE -> ATTN_SCORE_SOFTMAX -> O_PROJ -> RESIDUAL_1 ->
    RMSNORM_MLP -> ROUTER_TOP4 -> EXPERT_LOOP (slots 0..3) -> RESIDUAL_2 ->
    NEXT_LAYER -> DONE)
  - Bit-exact IEEE-754 FP32 residual addition (RNE)
  - KV cache ring slot allocation per layer
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List


def fp32_to_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def bits_to_fp32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def fp32_add_bits(a_bits: int, b_bits: int) -> int:
    """IEEE-754 binary32 addition (RNE) matching vec_add_fp32.sv."""
    res = bits_to_fp32(a_bits) + bits_to_fp32(b_bits)
    return fp32_to_bits(res)


@dataclass
class GptOssTopModel:
    max_layers: int = 32
    window_size: int = 128
    full_depth: int = 4096

    # KV cache ring state per layer
    wr_ptr: List[int] = field(default_factory=list)
    count: List[int] = field(default_factory=list)
    total_len: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.wr_ptr:
            self.wr_ptr = [0] * self.max_layers
            self.count = [0] * self.max_layers
            self.total_len = [0] * self.max_layers

    def kv_append(self, layer: int, sliding_en: bool) -> dict:
        depth = self.window_size if sliding_en else self.full_depth
        slot_idx = self.wr_ptr[layer]
        token_pos = self.total_len[layer]
        evicted = self.count[layer] == depth
        self.wr_ptr[layer] = (self.wr_ptr[layer] + 1) % depth
        if not evicted:
            self.count[layer] += 1
        self.total_len[layer] += 1
        return {
            "layer": layer,
            "slot_idx": slot_idx,
            "token_pos": token_pos,
            "evicted": evicted,
        }

    def expected_stage_sequence(self, num_layers: int) -> List[tuple]:
        """Return the expected (state_name, layer_idx, expert_slot) sequence."""
        seq = []
        for layer in range(num_layers):
            seq.extend([
                ("S_RMSNORM_ATTN", layer, 0),
                ("S_QKV_PROJ", layer, 0),
                ("S_ROPE", layer, 0),
                ("S_KV_UPDATE", layer, 0),
                ("S_ATTN_SCORE_SOFTMAX", layer, 0),
                ("S_O_PROJ", layer, 0),
                ("S_RESIDUAL_1", layer, 0),
                ("S_RMSNORM_MLP", layer, 0),
                ("S_ROUTER_TOP4", layer, 0),
            ])
            for slot in range(4):
                seq.append(("S_EXPERT_LOOP", layer, slot))
            seq.append(("S_RESIDUAL_2", layer, 0))
        return seq
