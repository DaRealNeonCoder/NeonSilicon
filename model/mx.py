"""Golden reference for OCP Microscaling (MX) formats.

Written straight from the spec tables on purpose: no shift tricks, so it
cannot share a bug with the RTL. Phase 1 adds a bit-exact C++ model checked
against NeonEngine's logit dumps; this file stays as the readable reference.
"""

# OCP MX v1.0, FP4 E2M1: 1 sign bit, 2 exponent bits (bias 1), 1 mantissa bit.
# No inf or NaN. Index = the low 3 bits of the code.
E2M1_MAGNITUDE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1_value(code: int) -> float:
    """The real value of a 4-bit E2M1 code."""
    if not 0 <= code < 16:
        raise ValueError(f"E2M1 code out of range: {code}")
    mag = E2M1_MAGNITUDE[code & 7]
    return -mag if code & 8 else mag


def e2m1_mul_x2(a: int, code: int) -> int:
    """a * value(code) * 2 as an exact integer (the RTL's p2 output)."""
    x2 = a * e2m1_value(code) * 2
    if x2 != int(x2):
        raise AssertionError("E2M1 product times two must be an integer")
    return int(x2)
