"""Independent IEEE-754 binary32 (FP32) vector adder golden model.

Matches rtl/norm/vec_add_fp32.sv bit-for-bit:
- Round-to-nearest-even (RNE)
- Full IEEE-754 normal, subnormal, +/-0, +/-inf, and canonical qNaN (0x7FC00000)
"""

import struct

QNAN_U32 = 0x7FC0_0000
PINF_U32 = 0x7F80_0000
NINF_U32 = 0xFF80_0000
PZERO_U32 = 0x0000_0000
NZERO_U32 = 0x8000_0000


def u32_to_f32(u: int) -> float:
    return struct.unpack(">f", struct.pack(">I", u & 0xFFFF_FFFF))[0]


def f32_to_u32(f: float) -> int:
    try:
        return struct.unpack(">I", struct.pack(">f", f))[0]
    except OverflowError:
        return PINF_U32 if f > 0 else NINF_U32


def is_nan_u32(u: int) -> bool:
    return ((u >> 23) & 0xFF) == 0xFF and (u & 0x7F_FFFF) != 0


def is_inf_u32(u: int) -> bool:
    return ((u >> 23) & 0xFF) == 0xFF and (u & 0x7F_FFFF) == 0


def fp32_add_u32(a_u32: int, b_u32: int) -> int:
    """Bit-exact IEEE-754 binary32 addition (a + b) returning uint32."""
    a_u32 &= 0xFFFF_FFFF
    b_u32 &= 0xFFFF_FFFF

    if is_nan_u32(a_u32) or is_nan_u32(b_u32):
        return QNAN_U32

    if is_inf_u32(a_u32) and is_inf_u32(b_u32):
        if (a_u32 >> 31) != (b_u32 >> 31):
            return QNAN_U32
        return a_u32

    if is_inf_u32(a_u32):
        return a_u32
    if is_inf_u32(b_u32):
        return b_u32

    fa = u32_to_f32(a_u32)
    fb = u32_to_f32(b_u32)
    res = f32_to_u32(fa + fb)
    if is_nan_u32(res):
        return QNAN_U32
    return res
