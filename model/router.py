"""Bit-accurate golden model for rtl/moe/router_top4.sv (gpt-oss-20b Top-4 of 32 MoE router)."""
from __future__ import annotations

import struct


def fp_to_key(bits: int, width: int = 32) -> int:
    mask = (1 << width) - 1
    sign_bit = 1 << (width - 1)
    bits &= mask
    if (bits & (sign_bit - 1)) == 0:
        bits = 0  # canonicalize -0.0 to +0.0
    if bits & sign_bit:
        return (~bits) & mask
    return bits | sign_bit


def router_top4_ref(logits_bits: list[int], width: int = 32) -> tuple[list[int], list[int]]:
    """Return (top4_logit_bits, top4_ids) matching rtl/moe/router_top4.sv bit-for-bit."""
    indexed = [(fp_to_key(b, width), -i, b & ((1 << width) - 1), i) for i, b in enumerate(logits_bits)]
    indexed.sort(reverse=True)
    top = indexed[:4]
    return [t[2] for t in top], [t[3] for t in top]


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]
