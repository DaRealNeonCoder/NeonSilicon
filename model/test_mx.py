"""Check the golden table against the E2M1 formula from the spec."""

import pytest

from model.mx import e2m1_mul_x2, e2m1_value


def spec_formula(code: int) -> float:
    # value = (-1)^s * 2^(e - bias) * (1 + m/2) for normals (e > 0),
    #         (-1)^s * 2^(1 - bias) * (m/2)     for subnormals (e == 0), bias = 1.
    s, e, m = code >> 3, (code >> 1) & 3, code & 1
    mag = 2.0 ** (e - 1) * (1 + m / 2) if e else m / 2
    return -mag if s else mag


@pytest.mark.parametrize("code", range(16))
def test_table_matches_formula(code):
    assert e2m1_value(code) == spec_formula(code)


def test_negative_zero_is_zero():
    assert e2m1_value(0b1000) == 0.0
    assert e2m1_mul_x2(-5, 0b1000) == 0


def test_out_of_range():
    with pytest.raises(ValueError):
        e2m1_value(16)
