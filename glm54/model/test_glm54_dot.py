from glm54.model.mxdot_dual_row import dot


def test_mixed_block_scale_and_sign():
    # Unit FP8 activations, alternating -6 and +0.5 FP4 weights.
    act = (128 << 256) | int("38"*32, 16)
    weights = (126 << 256) | int("ff"*16 + "1f"*16, 16)
    assert dot(act, weights, False) == (-88 << 18, -18)
    assert dot(act, weights, True) is None
    assert dot(act, 255 << 256, False) is None


def test_fp8_limits_and_cancellation():
    maximum = (254 << 256) | int("7e"*32, 16)
    negative = (254 << 256) | int("fe"*32, 16)
    expected = (32 * 448**2) << 18
    assert expected < 1 << 41
    assert dot(maximum, maximum, True) == (expected, 236)
    assert dot(maximum, negative, True) == (-expected, 236)
    assert dot(maximum, int("fe7e"*16, 16), True) == (0, -18)
    assert dot(1, 1, True) == (1, -272)
