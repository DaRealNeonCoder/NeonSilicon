"""Microarchitecture model of rtl/mxdot_fma.sv: the same steps and bit widths as the RTL.

The golden model (`mxdot_model.fma_step`) says what the answer is; this file says how the
hardware gets it: |dot| normalized to bit 15, radix-4 multiply, 44-bit window with sticky,
borrow of the sticky on subtraction, 44-bit leading-zero count, round to nearest even. Testing
it against fma_step checks the algorithm (the "one window is enough" argument in the RTL
header) before any simulator runs; the RTL is then checked against fma_step directly.
"""
from __future__ import annotations

M40 = (1 << 40) - 1
M44 = (1 << 44) - 1


def fma_uarch(acc: int, ovf: bool, dx: int, e: int, dot: int) -> tuple[int, bool]:
    # CHK
    ex = (dx >> 23) & 0xFF
    es = ex + e - 128
    if ovf or dot == 0 or ex == 0 or (ex != 255 and es <= 0):
        return acc, ovf
    if ex == 255 or es >= 255:
        return acc, True
    mx = (dx & 0x7FFFFF) | 0x800000
    dabs = abs(dot)
    lzd = 16 - dabs.bit_length()
    t_neg = (dx >> 31) ^ (1 if dot < 0 else 0)
    mx3 = 3 * mx

    # MUL: {ph, pl} = ({ph + digit * mx, pl} >> 2), 8 times
    ph, pl = 0, (dabs << lzd) & 0xFFFF
    for _ in range(8):
        pp = (0, mx, 2 * mx, mx3)[pl & 3]
        t = ph + pp
        assert t < (1 << 27)
        reg = ((t << 16) | pl) >> 2
        ph, pl = reg >> 16, reg & 0xFFFF
        assert ph < (1 << 25)
    prod = ((ph & 0xFFFFFF) << 16) | pl
    assert (1 << 38) <= prod < (1 << 40)

    # ORDER
    mt = prod if prod >> 39 else (prod << 1) & M40
    wt = es - 111 - lzd - (0 if prod >> 39 else 1)
    acc_zero = (acc & 0x7FFFFFFF) == 0
    ma = (1 << 39) | ((acc & 0x7FFFFF) << 16)
    wa = ((acc >> 23) & 0xFF) - 127
    a_big = (not acc_zero) and (wa > wt or (wa == wt and ma >= mt))
    if a_big:
        mbig, wbig, sbig, msml, d = ma, wa, acc >> 31, mt, wa - wt
    else:
        mbig, wbig, sbig = mt, wt, t_neg
        msml, d = (0, 0) if acc_zero else (ma, wt - wa)
    eff_sub = (not acc_zero) and ((acc >> 31) != t_neg)

    # SHIFT
    placed = msml << 3
    if d >= 44:
        shifted, sticky = 0, int(placed != 0)
    else:
        shifted, sticky = placed >> d, int((placed & ((1 << d) - 1)) != 0)
    wb = mbig << 3

    # ADD
    s = (wb - shifted - sticky) if eff_sub else (wb + shifted)
    assert 0 <= s <= M44, s

    # NORM
    if s == 0:
        return 0, False
    lz = 44 - s.bit_length()
    sn = (s << lz) & M44

    # ROUND
    m24 = sn >> 20
    guard = (sn >> 19) & 1
    sticky_r = int((sn & ((1 << 19) - 1)) != 0) | sticky
    rup = guard & (sticky_r | (m24 & 1))
    mr = m24 + rup
    er = wbig + 128 - lz + (1 if mr >> 24 else 0)
    if er >= 255:
        return acc, True
    if er <= 0:
        return 0, False
    frac = (mr >> 1) & 0x7FFFFF if mr >> 24 else mr & 0x7FFFFF
    return (sbig << 31) | (er << 23) | frac, False
