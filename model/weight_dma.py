"""Independent Python golden model for rtl/mem/weight_dma.sv.

Models the Weight-Streaming DMA: given a descriptor (base_addr, num_words, stride)
and a 32-bit word-addressable memory (or SdramChip / expected memory dict),
produces the exact sequence of (data, last) 32-bit output beats.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class DmaDescriptor:
    base_addr: int
    num_words: int
    stride: int = 4  # byte stride per word (4 = sequential 32-bit words)


def stream_weights(
    read_word: Callable[[int], int],
    desc: DmaDescriptor,
    addr_mask: int = (1 << 25) - 1,
) -> list[tuple[int, bool]]:
    """Return the exact list of (word_32b, last) pairs for a DMA descriptor."""
    if desc.num_words == 0:
        return []

    out: list[tuple[int, bool]] = []
    addr = desc.base_addr & addr_mask
    for i in range(desc.num_words):
        word_addr = addr & ~0x3
        val = read_word(word_addr) & 0xFFFFFFFF
        is_last = (i == desc.num_words - 1)
        out.append((val, is_last))
        addr = (addr + desc.stride) & addr_mask
    return out
