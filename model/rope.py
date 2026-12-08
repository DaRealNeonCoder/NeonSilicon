"""Bit-exact golden model for rtl/attn/rope_yarn.sv.

Implements IEEE 754 binary32 Rotary Position Embedding (RoPE) with a 16-bit
normalized phase input phi in [0, 65535] representing theta = 2*pi*phi/65536:
    y0 = x0 * cos(theta) - x1 * sin(theta)
    y1 = x0 * sin(theta) + x1 * cos(theta)

16-bit unsigned phase wraps modulo 2*pi natively for arbitrary YaRN context
lengths. Trig uses a 64-segment quarter-wave PWL ROM in Q1.16 with exact
quadrant symmetry; internal products and alignment use 44-bit significands +
sticky bit with round-to-nearest-even (RNE) FP32 packing and subnormal FTZ.
"""
from __future__ import annotations

import math
import struct

QNAN_U32 = 0x7FC00000

# 64-segment quarter-wave PWL ROM for sin(pi/2 * i/64) in Q1.16 (1.0 == 65536)
SIN_VAL_ROM: tuple[int, ...] = tuple(
    round(math.sin((math.pi / 2.0) * (i / 64.0)) * 65536.0)
    for i in range(64)
)
SIN_DELTA_ROM: tuple[int, ...] = tuple(
    round(
        (
            math.sin((math.pi / 2.0) * ((i + 1) / 64.0))
            - math.sin((math.pi / 2.0) * (i / 64.0))
        )
        * 65536.0
    )
    for i in range(64)
)


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _quarter_sin_q16(u: int) -> int:
    """Evaluate sin(pi/2 * u / 16384) in Q1.16 for u in [0, 16384]."""
    if u >= 16384:
        return 65536
    idx = (u >> 8) & 0x3F
    frac = u & 0xFF
    val = SIN_VAL_ROM[idx] + ((SIN_DELTA_ROM[idx] * frac + 128) >> 8)
    return min(val, 65536)


def sincos_q16(phi: int) -> tuple[int, bool, int, bool]:
    """Return (cos_mag, cos_neg, sin_mag, sin_neg) in Q1.16 for 16-bit phase phi."""
    phi &= 0xFFFF
    quad = (phi >> 14) & 0x3
    qphase = phi & 0x3FFF
    s_q = _quarter_sin_q16(qphase)
    c_q = 65536 if qphase == 0 else _quarter_sin_q16(16384 - qphase)

    if quad == 0:
        sin_mag, sin_neg = s_q, False
        cos_mag, cos_neg = c_q, False
    elif quad == 1:
        sin_mag, sin_neg = c_q, False
        cos_mag, cos_neg = s_q, (s_q != 0)
    elif quad == 2:
        sin_mag, sin_neg = s_q, (s_q != 0)
        cos_mag, cos_neg = c_q, (c_q != 0)
    else:
        sin_mag, sin_neg = c_q, (c_q != 0)
        cos_mag, cos_neg = s_q, False
    return cos_mag, cos_neg, sin_mag, sin_neg


def _unpack_fp32_ftz(bits: int) -> tuple[bool, int, int, bool, bool]:
    """Unpack IEEE FP32 into (neg, exp, sig24, is_zero, is_special)."""
    bits &= 0xFFFFFFFF
    s = bool((bits >> 31) & 1)
    e = (bits >> 23) & 0xFF
    f = bits & 0x7FFFFF
    if e == 255:
        return s, e, 0, False, True
    if e == 0:
        return False, 0, 0, True, False
    return s, e, (1 << 23) | f, False, False


def _add_aligned_pack(
    p_a: int, e_a: int, neg_a: bool,
    p_b: int, e_b: int, neg_b: bool,
) -> int:
    """Add two 40-bit products p * 2^(e - 127 - 39) with 44-bit alignment + sticky + RNE pack."""
    if p_a == 0 and p_b == 0:
        return 0

    if p_a == 0:
        e_base = e_b
        sum_45 = p_b << 4
        res_stk = 0
        res_neg = neg_b
    elif p_b == 0:
        e_base = e_a
        sum_45 = p_a << 4
        res_stk = 0
        res_neg = neg_a
    else:
        if e_a >= e_b:
            e_big, p_big, s_big = e_a, p_a, neg_a
            e_small, p_small, s_small = e_b, p_b, neg_b
        else:
            e_big, p_big, s_big = e_b, p_b, neg_b
            e_small, p_small, s_small = e_a, p_a, neg_a

        e_base = e_big
        diff = e_big - e_small
        a44 = p_big << 4
        small44 = p_small << 4
        if diff == 0:
            b44 = small44
            stk = 0
        elif diff >= 44:
            b44 = 0
            stk = 1
        else:
            b44 = small44 >> diff
            stk = 1 if (small44 & ((1 << diff) - 1)) != 0 else 0

        if s_big == s_small:
            sum_45 = a44 + b44
            res_stk = stk
            res_neg = s_big
        elif a44 > b44:
            sum_45 = a44 - b44 - stk
            res_stk = stk
            res_neg = s_big
        elif b44 > a44:
            sum_45 = b44 - a44
            res_stk = stk
            res_neg = s_small
        else:
            sum_45 = 0
            res_stk = 0
            res_neg = False

    if sum_45 == 0:
        return 0

    msb = sum_45.bit_length() - 1  # in [0..44]
    norm = sum_45 << (44 - msb)
    m24 = (norm >> 21) & 0xFFFFFF
    guard = (norm >> 20) & 1
    sticky = (1 if (norm & 0xFFFFF) != 0 else 0) | res_stk
    rup = guard & (sticky | (m24 & 1))
    mr = m24 + rup
    carry = (mr >> 24) & 1
    exp_final = e_base + msb - 43 + carry

    if exp_final <= 0:
        return 0
    if exp_final >= 255:
        return QNAN_U32
    frac = ((mr >> 1) if carry else mr) & 0x7FFFFF
    return ((1 if res_neg else 0) << 31) | ((exp_final & 0xFF) << 23) | frac


def rope_yarn_step(x0_u32: int, x1_u32: int, phi_u16: int) -> tuple[int, int]:
    """Bit-exact golden model matching rtl/attn/rope_yarn.sv."""
    s0, e0, sig0, z0, sp0 = _unpack_fp32_ftz(x0_u32)
    s1, e1, sig1, z1, sp1 = _unpack_fp32_ftz(x1_u32)

    if sp0 or sp1:
        return QNAN_U32, QNAN_U32

    cos_mag, cos_neg, sin_mag, sin_neg = sincos_q16(phi_u16)

    p0c = 0 if (z0 or cos_mag == 0) else (sig0 * cos_mag)
    p1s = 0 if (z1 or sin_mag == 0) else (sig1 * sin_mag)
    p0s = 0 if (z0 or sin_mag == 0) else (sig0 * sin_mag)
    p1c = 0 if (z1 or cos_mag == 0) else (sig1 * cos_mag)

    # y0 = x0 * cos - x1 * sin
    y0_u32 = _add_aligned_pack(
        p0c, e0, s0 ^ cos_neg,
        p1s, e1, (s1 ^ sin_neg) ^ True,
    )
    # y1 = x0 * sin + x1 * cos
    y1_u32 = _add_aligned_pack(
        p0s, e0, s0 ^ sin_neg,
        p1c, e1, s1 ^ cos_neg,
    )
    return y0_u32, y1_u32


def yarn_inv_freq(
    head_dim: int = 64,
    base: float = 150000.0,
    factor: float = 32.0,
    orig_max_pos: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> list[float]:
    """Compute YaRN inverse frequencies (gpt-oss-20b defaults) for dim pairs 0..head_dim/2-1."""
    def find_correction_dim(num_rotations: float) -> float:
        return (head_dim * math.log(orig_max_pos / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))

    low = max(math.floor(find_correction_dim(beta_fast)), 0)
    high = min(math.ceil(find_correction_dim(beta_slow)), head_dim - 1)
    freqs: list[float] = []
    for i in range(head_dim // 2):
        dim_idx = 2 * i
        freq_extra = 1.0 / (base ** (dim_idx / head_dim))
        freq_inter = 1.0 / (factor * (base ** (dim_idx / head_dim)))
        if low == high:
            high_adj = high + 0.001
        else:
            high_adj = high
        linear = (i - low) / (high_adj - low)
        ramp = min(max(linear, 0.0), 1.0)
        # extrapolation_factor = 1 - ramp
        inv_f = freq_inter * ramp + freq_extra * (1.0 - ramp)
        freqs.append(inv_f)
    return freqs


def yarn_phase_u16(pos: int, inv_freq: float) -> int:
    """Quantize continuous YaRN angle pos * inv_freq to 16-bit normalized phase."""
    turns = (pos * inv_freq) / (2.0 * math.pi)
    return int(round(turns * 65536.0)) & 0xFFFF
