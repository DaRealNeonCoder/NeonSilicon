"""Bit-exact golden model for rtl/attn/online_softmax_sink.sv.

Implements FlashAttention-style streaming online softmax with an optional
learned per-head attention sink (and no-sink mode for MoE Top-4 router softmax):
  - Shared IEEE 754 binary32 RNE adder and multiplier with subnormal FTZ
  - 64-segment PWL exp(d) for d <= 0 using log2(e) range reduction + 2^(-f) ROM
  - 256-entry reciprocal LUT + 2 FP32 Newton-Raphson iterations for 1/l
"""
from __future__ import annotations

import math
import struct

QNAN_U32 = 0x7FC00000
PINF_U32 = 0x7F800000
NINF_U32 = 0xFF800000
ONE_F32 = 0x3F800000
TWO_F32 = 0x40000000

LOG2E_Q16 = round(math.log2(math.e) * 65536.0)  # 94548

# 64-segment PWL ROM for 2^(-f) on f in [0, 1), Q1.16 (1.0 == 65536)
EXP2_VAL_ROM: tuple[int, ...] = tuple(
    round((2.0 ** (-(i / 64.0))) * 65536.0)
    for i in range(64)
)
EXP2_DELTA_ROM: tuple[int, ...] = tuple(
    round(((2.0 ** (-(i / 64.0))) - (2.0 ** (-((i + 1) / 64.0)))) * 65536.0)
    for i in range(64)
)

# 256-entry 8-bit reciprocal LUT: 1 / (1 + (i + 0.5)/256) in Q0.16
RCP_LUT_Q16: tuple[int, ...] = tuple(
    round((1.0 / (1.0 + (i + 0.5) / 256.0)) * 65536.0)
    for i in range(256)
)


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def fp_to_key(bits: int) -> int:
    """Order-preserving unsigned 32-bit key for non-NaN IEEE FP32 (canonicalizes -0 to +0)."""
    bits &= 0xFFFFFFFF
    norm = 0 if (bits & 0x7FFFFFFF) == 0 else bits
    return (~norm & 0xFFFFFFFF) if (norm >> 31) else ((1 << 31) | (norm & 0x7FFFFFFF))


def fp32_mul_ftz(a_bits: int, b_bits: int) -> int:
    """Bit-exact IEEE 754 binary32 RNE multiply with subnormal FTZ."""
    a_bits &= 0xFFFFFFFF
    b_bits &= 0xFFFFFFFF
    sa, ea, fa = (a_bits >> 31) & 1, (a_bits >> 23) & 0xFF, a_bits & 0x7FFFFF
    sb, eb, fb = (b_bits >> 31) & 1, (b_bits >> 23) & 0xFF, b_bits & 0x7FFFFF
    s_out = sa ^ sb

    a_nan = (ea == 255) and (fa != 0)
    b_nan = (eb == 255) and (fb != 0)
    a_inf = (ea == 255) and (fa == 0)
    b_inf = (eb == 255) and (fb == 0)
    a_zero = (ea == 0)
    b_zero = (eb == 0)

    if a_nan or b_nan or (a_inf and b_zero) or (b_inf and a_zero):
        return QNAN_U32
    if a_inf or b_inf:
        return (s_out << 31) | PINF_U32
    if a_zero or b_zero:
        return 0

    ma = (1 << 23) | fa
    mb = (1 << 23) | fb
    prod = ma * mb  # 48-bit
    norm_shift = (prod >> 47) & 1
    if norm_shift:
        m24 = (prod >> 24) & 0xFFFFFF
        guard = (prod >> 23) & 1
        sticky = 1 if (prod & ((1 << 23) - 1)) != 0 else 0
    else:
        m24 = (prod >> 23) & 0xFFFFFF
        guard = (prod >> 22) & 1
        sticky = 1 if (prod & ((1 << 22) - 1)) != 0 else 0

    rup = guard & (sticky | (m24 & 1))
    mr = m24 + rup
    carry = (mr >> 24) & 1
    e_final = ea + eb - 127 + norm_shift + carry
    if e_final >= 255:
        return (s_out << 31) | PINF_U32
    if e_final <= 0:
        return 0
    frac = ((mr >> 1) if carry else mr) & 0x7FFFFF
    return (s_out << 31) | (e_final << 23) | frac


def fp32_add_ftz(a_bits: int, b_bits: int) -> int:
    """Bit-exact IEEE 754 binary32 RNE add with subnormal FTZ."""
    a_bits &= 0xFFFFFFFF
    b_bits &= 0xFFFFFFFF
    sa, ea, fa = (a_bits >> 31) & 1, (a_bits >> 23) & 0xFF, a_bits & 0x7FFFFF
    sb, eb, fb = (b_bits >> 31) & 1, (b_bits >> 23) & 0xFF, b_bits & 0x7FFFFF

    a_nan = (ea == 255) and (fa != 0)
    b_nan = (eb == 255) and (fb != 0)
    a_inf = (ea == 255) and (fa == 0)
    b_inf = (eb == 255) and (fb == 0)
    a_zero = (ea == 0)
    b_zero = (eb == 0)

    if a_nan or b_nan or (a_inf and b_inf and (sa != sb)):
        return QNAN_U32
    if a_inf:
        return (sa << 31) | PINF_U32
    if b_inf:
        return (sb << 31) | PINF_U32
    if a_zero and b_zero:
        return 0
    if a_zero:
        return (sb << 31) | (eb << 23) | fb
    if b_zero:
        return (sa << 31) | (ea << 23) | fa

    ma = (1 << 23) | fa
    mb = (1 << 23) | fb

    # Order so op_big >= op_small by (exp, mantissa)
    if (ea > eb) or (ea == eb and ma >= mb):
        ebig, mbig, sbig = ea, ma, sa
        esml, msml, ssml = eb, mb, sb
    else:
        ebig, mbig, sbig = eb, mb, sb
        esml, msml, ssml = ea, ma, sa

    diff = ebig - esml
    # 27-bit grid: [26:3] = 24-bit mantissa, [2:0] = G, R, S
    a27 = mbig << 3
    if diff == 0:
        b27 = msml << 3
        stk = 0
    elif diff >= 27:
        b27 = 0
        stk = 1
    else:
        s_ext = msml << 3
        b27 = s_ext >> diff
        stk = 1 if (s_ext & ((1 << diff) - 1)) != 0 else 0

    b27 |= stk
    if sbig == ssml:
        sum28 = a27 + b27
        if (sum28 >> 27) & 1:
            m24 = (sum28 >> 4) & 0xFFFFFF
            guard = (sum28 >> 3) & 1
            sticky = 1 if (sum28 & 0x7) != 0 else 0
            e_base = ebig + 1
        else:
            m24 = (sum28 >> 3) & 0xFFFFFF
            guard = (sum28 >> 2) & 1
            sticky = 1 if (sum28 & 0x3) != 0 else 0
            e_base = ebig
    else:
        diff28 = a27 - b27
        if diff28 == 0:
            return 0
        msb = diff28.bit_length() - 1  # in [0..26]
        shift_l = 26 - msb
        norm27 = diff28 << shift_l
        m24 = (norm27 >> 3) & 0xFFFFFF
        guard = (norm27 >> 2) & 1
        sticky = 1 if (norm27 & 0x3) != 0 else 0
        e_base = ebig - shift_l

    rup = guard & (sticky | (m24 & 1))
    mr = m24 + rup
    carry = (mr >> 24) & 1
    e_final = e_base + carry
    if e_final >= 255:
        return (sbig << 31) | PINF_U32
    if e_final <= 0:
        return 0
    frac = ((mr >> 1) if carry else mr) & 0x7FFFFF
    return (sbig << 31) | (e_final << 23) | frac


def exp_neg_pwl64(d_bits: int) -> int:
    """Compute exp(d) for d <= 0 in FP32 using log2(e) + 64-seg PWL 2^(-f) ROM."""
    d_bits &= 0xFFFFFFFF
    s = (d_bits >> 31) & 1
    e = (d_bits >> 23) & 0xFF
    f = d_bits & 0x7FFFFF

    if e == 255:
        if f != 0:
            return QNAN_U32
        return 0 if s else ONE_F32
    if e == 0 or s == 0:
        return ONE_F32
    if e >= 132:
        return 0
    if e <= 102:
        return ONE_F32

    sig24 = (1 << 23) | f
    prod = sig24 * LOG2E_Q16  # 41-bit
    z_q14 = prod >> (152 - e)
    if z_q14 == 0:
        return ONE_F32
    if z_q14 >= 24 * 16384:
        return 0

    k = z_q14 >> 14
    f_q14 = z_q14 & 0x3FFF
    idx = (f_q14 >> 8) & 0x3F
    frac = f_q14 & 0xFF
    m_q16 = EXP2_VAL_ROM[idx] - ((EXP2_DELTA_ROM[idx] * frac + 128) >> 8)

    if m_q16 >= 65536:
        return ((127 - k) << 23)
    return ((126 - k) << 23) | ((m_q16 & 0x7FFF) << 8)


def rcp_lut_nr2(l_bits: int) -> int:
    """Compute 1/l via 8-bit reciprocal LUT + 2 FP32 Newton-Raphson steps."""
    l_bits &= 0xFFFFFFFF
    s = (l_bits >> 31) & 1
    e = (l_bits >> 23) & 0xFF
    f = l_bits & 0x7FFFFF

    if e == 255:
        return QNAN_U32 if (f != 0) else 0
    if e == 0:
        return (s << 31) | PINF_U32
    if s:
        return QNAN_U32

    m_fp32 = (127 << 23) | f  # m_l in [1.0, 2.0)
    lut_q16 = RCP_LUT_Q16[(f >> 15) & 0xFF]
    y = (126 << 23) | ((lut_q16 & 0x7FFF) << 8)
    for _ in range(2):
        ly = fp32_mul_ftz(m_fp32, y)
        corr = fp32_add_ftz(TWO_F32, ly ^ 0x80000000)
        y = fp32_mul_ftz(y, corr)

    ye = (y >> 23) & 0xFF
    yf = y & 0x7FFFFF
    e_out = ye - (e - 127)
    if e_out <= 0:
        return 0
    if e_out >= 255:
        return PINF_U32
    return (e_out << 23) | yf


class OnlineSoftmaxSinkModel:
    """Stateful streaming model matching rtl/attn/online_softmax_sink.sv bit-for-bit."""

    def __init__(self) -> None:
        self.m: int = NINF_U32
        self.l: int = 0
        self.has_val: bool = False

    def start(self, use_sink: bool, sink_logit_bits: int = 0) -> None:
        if use_sink:
            self.m = sink_logit_bits & 0xFFFFFFFF
            self.l = ONE_F32
            self.has_val = True
        else:
            self.m = NINF_U32
            self.l = 0
            self.has_val = False

    def step(self, score_bits: int) -> tuple[int, int, int, int]:
        """Process one score; return (scale_old, weight_t, m_out, l_out) as FP32 uint32."""
        score_bits &= 0xFFFFFFFF
        if not self.has_val:
            self.m = score_bits
            self.l = ONE_F32
            self.has_val = True
            return 0, ONE_F32, self.m, self.l

        if fp_to_key(score_bits) > fp_to_key(self.m):
            diff = fp32_add_ftz(self.m, score_bits ^ 0x80000000)
            scale_old = exp_neg_pwl64(diff)
            weight_t = ONE_F32
            self.m = score_bits
            l_scaled = fp32_mul_ftz(self.l, scale_old)
            self.l = fp32_add_ftz(l_scaled, ONE_F32)
        else:
            diff = fp32_add_ftz(score_bits, self.m ^ 0x80000000)
            scale_old = ONE_F32
            weight_t = exp_neg_pwl64(diff)
            self.l = fp32_add_ftz(self.l, weight_t)
        return scale_old, weight_t, self.m, self.l

    def finalize(self) -> int:
        return rcp_lut_nr2(self.l)
