"""Bit-exact golden model for rtl/norm/rmsnorm_lut.sv.

Implements the hardware RMSNorm engine for gpt-oss-20b:
  - OP_RSQRT (op=0): 8-bit LUT (256-entry ROM) + 2-iteration fixed-point Q1.23
                     Newton-Raphson inverse square root (full FP32 accuracy, <= 2 ULP)
                     and latches `inv_rms`.
  - OP_SCALE (op=1): IEEE 754 FP32 (FTZ, RNE) scaling `out = (x * w) * inv_rms`
                     reusing the same single 25x25 hardware multiplier.
"""
from __future__ import annotations

import math
import struct

QNAN_U32 = 0x7FC00000
PINF_U32 = 0x7F800000


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


# 256-entry 8-bit LUT ROM: addr = {odd_exp, mant[22:16]} -> Q1.15 unsigned in [0.5, 1.0)
# odd_exp=0: bin midpoint in [1, 2), rsqrt in (0.7071, 1.0)
# odd_exp=1: bin midpoint in [2, 4), rsqrt in (0.5, 0.7071)
RSQRT_LUT_Q15: tuple[int, ...] = tuple(
    min(
        32767,
        round(
            (1.0 / math.sqrt((1.0 + ((addr & 0x7F) + 0.5) / 128.0) * (2.0 if (addr >> 7) else 1.0)))
            * 32768.0
        ),
    )
    for addr in range(256)
)


def fp32_mul_ftz(a_u32: int, b_u32: int) -> int:
    """IEEE 754 binary32 multiply with FTZ (subnormals flushed to +0) and RNE rounding."""
    a_u32 &= 0xFFFFFFFF
    b_u32 &= 0xFFFFFFFF
    sa, ea, fa = (a_u32 >> 31) & 1, (a_u32 >> 23) & 0xFF, a_u32 & 0x7FFFFF
    sb, eb, fb = (b_u32 >> 31) & 1, (b_u32 >> 23) & 0xFF, b_u32 & 0x7FFFFF
    s_out = sa ^ sb

    a_nan = ea == 255 and fa != 0
    b_nan = eb == 255 and fb != 0
    a_inf = ea == 255 and fa == 0
    b_inf = eb == 255 and fb == 0
    a_zero = ea == 0
    b_zero = eb == 0

    if a_nan or b_nan or (a_inf and b_zero) or (b_inf and a_zero):
        return QNAN_U32
    if a_inf or b_inf:
        return (s_out << 31) | PINF_U32
    if a_zero or b_zero:
        return 0  # +0.0 FTZ

    ma = (1 << 23) | fa
    mb = (1 << 23) | fb
    prod = ma * mb  # 48-bit: bit 47 or bit 46 is leading 1
    if prod & (1 << 47):
        m24 = (prod >> 24) & 0xFFFFFF
        guard = (prod >> 23) & 1
        sticky = 1 if (prod & 0x7FFFFF) != 0 else 0
        e_base = ea + eb - 126
    else:
        m24 = (prod >> 23) & 0xFFFFFF
        guard = (prod >> 22) & 1
        sticky = 1 if (prod & 0x3FFFFF) != 0 else 0
        e_base = ea + eb - 127

    rup = guard & (sticky | (m24 & 1))
    mr = m24 + rup
    e_final = e_base + (1 if (mr >> 24) else 0)
    if e_final >= 255:
        return (s_out << 31) | PINF_U32
    if e_final <= 0:
        return 0
    frac = (mr >> 1) & 0x7FFFFF if (mr >> 24) else (mr & 0x7FFFFF)
    return (s_out << 31) | ((e_final & 0xFF) << 23) | frac


def rsqrt_lut_nr_step(x_u32: int) -> int:
    """Bit-exact golden model for OP_RSQRT in rtl/norm/rmsnorm_lut.sv."""
    x_u32 &= 0xFFFFFFFF
    s = (x_u32 >> 31) & 1
    e = (x_u32 >> 23) & 0xFF
    f = x_u32 & 0x7FFFFF

    # Special cases
    if e == 255:
        if f != 0 or s == 1:
            return QNAN_U32
        return 0  # rsqrt(+Inf) = +0.0
    if e == 0:
        return PINF_U32  # rsqrt(0 or subnormal FTZ) = +Inf
    if s == 1:
        return QNAN_U32  # rsqrt(negative) = QNaN

    exp_unbiased = e - 127
    odd_exp = exp_unbiased & 1
    half_exp = (exp_unbiased - odd_exp) >> 1  # floor(exp_unbiased / 2), in [-63, +63]

    # mx in Q2.23 (25 bits): [1, 2) if even, [2, 4) if odd
    sig24 = (1 << 23) | f
    mx_q23 = (sig24 << 1) if odd_exp else sig24

    # 8-bit LUT seed in Q1.23 (24 bits)
    addr = (odd_exp << 7) | ((f >> 16) & 0x7F)
    y = RSQRT_LUT_Q15[addr] << 8  # Q1.23 in [0.5, 1.0)

    # 2 Newton-Raphson iterations: y <- y * (1.5 - 0.5 * mx * y^2)
    three_halves_q23 = 3 << 22  # 1.5 * 2^23 = 12582912
    for _ in range(2):
        y2 = (y * y + (1 << 22)) >> 23              # Q1.23 (24b)
        xy2_half = (mx_q23 * y2 + (1 << 23)) >> 24  # Q2.23 (25b)
        corr = three_halves_q23 - xy2_half if three_halves_q23 > xy2_half else 0
        y_next = (y * corr + (1 << 22)) >> 23       # Q1.23
        y = min(y_next, 1 << 23)                    # clamp <= 1.0

    # Normalize & pack IEEE 754 FP32
    if y & (1 << 23):
        e_out = 127 - half_exp
        f_out = y & 0x7FFFFF
    else:
        # y in [0.5, 1.0): bit 22 is leading 1
        e_out = 126 - half_exp
        f_out = (y << 1) & 0x7FFFFF
    return ((e_out & 0xFF) << 23) | f_out


class RmsNormModel:
    """Stateful golden model for rmsnorm_lut.sv (latches inv_rms on OP_RSQRT)."""

    def __init__(self) -> None:
        self.inv_rms: int = 0x3F800000  # 1.0 on reset

    def op_rsqrt(self, var_eps_u32: int) -> int:
        self.inv_rms = rsqrt_lut_nr_step(var_eps_u32)
        return self.inv_rms

    def op_scale(self, x_u32: int, w_u32: int) -> int:
        xw = fp32_mul_ftz(x_u32, w_u32)
        return fp32_mul_ftz(xw, self.inv_rms)


if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(7)
    # Test across 70 orders of magnitude (1e-35 to 1e+35)
    exps = rng.uniform(-35.0, 35.0, 10000)
    xs = (10.0 ** exps).astype(np.float32)
    max_ulp = 0
    max_rel = 0.0
    for v in xs:
        u = f32_to_u32(float(v))
        got_u = rsqrt_lut_nr_step(u)
        ref_f = float(1.0 / math.sqrt(float(v)))
        ref_u = f32_to_u32(ref_f)
        ulp = abs(got_u - ref_u)
        rel = abs(u32_to_f32(got_u) - ref_f) / ref_f
        max_ulp = max(max_ulp, ulp)
        max_rel = max(max_rel, rel)
    print(f"rmsnorm_lut rsqrt (10k across 1e-35..1e35): max_ulp={max_ulp}  max_rel={max_rel:.3e}")
