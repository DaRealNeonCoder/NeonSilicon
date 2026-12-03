"""Bit-exact golden model for rtl/act/swiglu_pwl64.sv.

Implements the gpt-oss-20b Clamped SwiGLU activation:
    gate_c = min(gate, 7.0)
    up_c   = clip(up, -7.0, 7.0)
    out    = (up_c + 1.0) * gate_c * sigmoid_pwl64(1.702 * gate_c)

Interface: IEEE 754 binary32 (`uint32` bit patterns) in and out.
Internal datapath: clamped Q4.14 fixed-point + 64-segment PWL sigmoid ROM on [0, 10]
with odd symmetry + round-to-nearest-even FP32 packer.
"""
from __future__ import annotations

import math
import struct

QNAN_U32 = 0x7FC00000
LIMIT_Q14 = 7 * 16384          # +7.0 in Q4.14 = 114688
GATE_NEG_CUTOFF_Q14 = 6 * 16384  # -6.0 in Q4.14 (1.702 * -6.0 = -10.212 < -10.0 => sig == 0)
ONE_Q14 = 16384                # 1.0 in Q4.14
K_SEG_Q12 = round(1.702 * 64.0 / 10.0 * 4096.0)  # 44617

# 64-segment PWL ROM for sigmoid(z) on z in [0, 10], Q1.16 format (1.0 == 65536)
PWL_VAL_ROM: tuple[int, ...] = tuple(
    round((1.0 / (1.0 + math.exp(-(i * 10.0 / 64.0)))) * 65536.0)
    for i in range(64)
)
PWL_DELTA_ROM: tuple[int, ...] = tuple(
    round(
        (
            1.0 / (1.0 + math.exp(-((i + 1) * 10.0 / 64.0)))
            - 1.0 / (1.0 + math.exp(-(i * 10.0 / 64.0)))
        )
        * 65536.0
    )
    for i in range(64)
)


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _fp32_to_clamped_q14(bits: int, is_gate: bool) -> tuple[int, bool, bool, bool]:
    """Convert FP32 uint32 to (mag_q14, neg, is_zero_out, is_nan).

    For gate: values > +7.0 clamp to +7.0; values <= -6.0 set is_zero_out=True.
    For up:   values clamp to [-7.0, +7.0].
    """
    bits &= 0xFFFFFFFF
    s = (bits >> 31) & 1
    e = (bits >> 23) & 0xFF
    f = bits & 0x7FFFFF

    if e == 255:
        if f != 0:
            return 0, False, False, True
        # Inf
        if s == 0:
            return LIMIT_Q14, False, False, False
        if is_gate:
            return 0, True, True, False
        return LIMIT_Q14, True, False, False

    if e == 0 or e <= 112:
        # Subnormal, zero, or |val| < 2^-14
        return 0, bool(s), is_gate, False

    if e >= 130:
        # |val| >= 8.0 > 7.0
        if s == 0:
            return LIMIT_Q14, False, False, False
        if is_gate:
            return 0, True, True, False
        return LIMIT_Q14, True, False, False

    # 113 <= e <= 129: shift = 136 - e in [7, 23]
    sig24 = (1 << 23) | f
    shift = 136 - e
    # Round-to-nearest-half-up (matches RTL: (sig24 >> (shift-1)) + 1 >> 1)
    mag = ((sig24 >> (shift - 1)) + 1) >> 1

    if s == 0:
        if mag > LIMIT_Q14:
            mag = LIMIT_Q14
        return mag, False, (is_gate and mag == 0), False
    else:
        if is_gate:
            if mag >= GATE_NEG_CUTOFF_Q14:
                return 0, True, True, False
            return mag, True, (mag == 0), False
        else:
            if mag > LIMIT_Q14:
                mag = LIMIT_Q14
            return mag, True, False, False


def swiglu_pwl64_step(gate_u32: int, up_u32: int) -> int:
    """Bit-exact golden model matching rtl/act/swiglu_pwl64.sv."""
    g_mag, g_neg, g_zero, g_nan = _fp32_to_clamped_q14(gate_u32, is_gate=True)
    u_mag, u_neg, _, u_nan = _fp32_to_clamped_q14(up_u32, is_gate=False)

    if g_nan or u_nan:
        return QNAN_U32
    if g_zero or g_mag == 0:
        return 0

    # Stage 1: 64-segment PWL sigmoid on [0, 10]
    p_seg = g_mag * K_SEG_Q12  # Q7.26 (max 114688 * 44617 < 2^33)
    seg_int = (p_seg >> 26) & 0x7F
    if seg_int >= 64:
        sig_pos = 65536
    else:
        frac = (p_seg >> 16) & 0x3FF
        sig_pos = PWL_VAL_ROM[seg_int] + ((PWL_DELTA_ROM[seg_int] * frac + 512) >> 10)
        if sig_pos > 65536:
            sig_pos = 65536

    sig_q16 = (65536 - sig_pos) if g_neg else sig_pos

    # Stage 2: glu = |g| * sig (Q4.14), up1 = up_c + 1.0 (signed Q5.14)
    glu_mag = (g_mag * sig_q16 + 32768) >> 16
    u_signed = -u_mag if u_neg else u_mag
    up1_s = u_signed + ONE_Q14
    up1_neg = up1_s < 0
    up1_mag = -up1_s if up1_neg else up1_s
    out_neg = g_neg ^ up1_neg

    # Stage 3: prod_mag = |up + 1| * |glu| (Q6.28, fits in 34 bits: max 56 * 2^28)
    prod_mag = up1_mag * glu_mag
    if prod_mag == 0:
        return 0

    # Stage 4: normalize 34-bit unsigned Q6.28 -> IEEE 754 FP32 (RNE)
    msb = prod_mag.bit_length() - 1  # 0..33
    norm = prod_mag << (33 - msb)
    m24 = (norm >> 10) & 0xFFFFFF
    guard = (norm >> 9) & 1
    sticky = 1 if (norm & 0x1FF) != 0 else 0
    rup = guard & (sticky | (m24 & 1))
    mr = m24 + rup
    exp = 99 + msb + (1 if (mr >> 24) else 0)
    frac = (mr >> 1) & 0x7FFFFF if (mr >> 24) else (mr & 0x7FFFFF)
    return ((1 if out_neg else 0) << 31) | ((exp & 0xFF) << 23) | frac


def swiglu_fp32_ref(gate: float, up: float) -> float:
    g = min(gate, 7.0)
    u = max(-7.0, min(7.0, up))
    z = 1.702 * g
    if z >= 80.0:
        sig = 1.0
    elif z <= -80.0:
        sig = 0.0
    else:
        sig = 1.0 / (1.0 + math.exp(-z))
    return float((u + 1.0) * g * sig)


if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(42)
    g = rng.normal(0.0, 2.5, 10000).astype(np.float32)
    u = rng.normal(0.0, 2.5, 10000).astype(np.float32)
    got = np.array([u32_to_f32(swiglu_pwl64_step(f32_to_u32(float(a)), f32_to_u32(float(b)))) for a, b in zip(g, u)])
    ref = np.array([swiglu_fp32_ref(float(a), float(b)) for a, b in zip(g, u)])
    max_abs = float(np.max(np.abs(got - ref)))
    rel_rmse = float(np.sqrt(np.mean((got - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
    print(f"swiglu_pwl64 vs FP32 ref (10k random): max_abs={max_abs:.4e}  rel_rmse={rel_rmse:.4e}  cos_sim={cos:.8f}")
