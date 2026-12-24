"""Exact 32-lane reference in units of 2**(scale_a + scale_b - 272)."""

from .e4m3_mul import units


def dot(act, weight, fp8):
    """Both arguments carry the scale in bits 263:256. None means NaN."""
    sa, sw = act >> 256, weight >> 256
    if 255 in (sa, sw):
        return None
    acc = 0
    for i in range(32):
        a = (act >> (8*i)) & 255
        x = units(a)
        if fp8:
            b = (weight >> (8*i)) & 255
            y = units(b)
            negative = b & 128
        else:
            b = (weight >> (4*i)) & 15
            y = (0, 1, 2, 3, 4, 6, 8, 12)[b & 7] * 256
            negative = b & 8
        if x is None or y is None:
            return None
        acc += -x*y if bool(a & 128) != bool(negative) else x*y
    return acc, sa + sw - 272
