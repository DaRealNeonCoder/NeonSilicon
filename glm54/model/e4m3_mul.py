"""E4M3FN values in units of the least subnormal, 2**-9."""


def units(code):
    magnitude = code & 127
    if magnitude == 127:
        return None
    if magnitude < 8:
        return magnitude
    return (8 + magnitude % 8) << (magnitude // 8 - 1)


def product(a, b):
    """Return sign and exact magnitude scaled by 2**18, or None for NaN."""
    x, y = units(a), units(b)
    if x is None or y is None:
        return None
    return (a ^ b) >> 7, x * y
