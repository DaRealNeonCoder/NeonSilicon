"""Golden model for rtl/top/gpt_oss_soc.sv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from model.gpt_oss_top import GptOssTopModel
from model.weight_dma import DmaDescriptor, stream_weights


@dataclass(frozen=True)
class SocAddrMap:
    qkv_num_words: int = 8
    o_proj_num_words: int = 4
    expert_num_words: int = 4
    weight_stride: int = 4
    layer_addr_stride: int = 0x001000
    qkv_addr_offset: int = 0x000000
    o_proj_addr_offset: int = 0x000400
    expert_addr_offset: int = 0x000800
    expert_slot_stride: int = 0x000100


class GptOssSocModel:
    """Bit-exact reference model for gpt_oss_soc."""

    def __init__(self, addr_map: SocAddrMap | None = None) -> None:
        self.top = GptOssTopModel()
        self.addr_map = addr_map or SocAddrMap()

    def expected_stage_sequence(self, num_layers: int) -> list[tuple[str, int, int]]:
        return self.top.expected_stage_sequence(num_layers)

    def gemv_descriptor(self, op: int, layer: int, expert_slot: int) -> DmaDescriptor:
        m = self.addr_map
        layer_base = layer * m.layer_addr_stride
        if op == 0:
            return DmaDescriptor(
                base_addr=layer_base + m.qkv_addr_offset,
                num_words=m.qkv_num_words,
                stride=m.weight_stride,
            )
        if op == 1:
            return DmaDescriptor(
                base_addr=layer_base + m.o_proj_addr_offset,
                num_words=m.o_proj_num_words,
                stride=m.weight_stride,
            )
        return DmaDescriptor(
            base_addr=layer_base + m.expert_addr_offset + expert_slot * m.expert_slot_stride,
            num_words=m.expert_num_words,
            stride=m.weight_stride,
        )

    def expected_gemv_stream(
        self,
        read_word: Callable[[int], int],
        op: int,
        layer: int,
        expert_slot: int,
    ) -> list[tuple[int, bool]]:
        desc = self.gemv_descriptor(op, layer, expert_slot)
        return stream_weights(read_word, desc)
