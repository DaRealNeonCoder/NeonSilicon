"""Unit tests for model/rope.py against FP64 RoPE + YaRN frequencies."""
from __future__ import annotations

import math
import random

from model.rope import (
    QNAN_U32,
    f32_to_u32,
    rope_yarn_step,
    sincos_q16,
    u32_to_f32,
    yarn_inv_freq,
    yarn_phase_u16,
)


def _fp64_rope(x0: float, x1: float, phi: int) -> tuple[float, float]:
    theta = 2.0 * math.pi * (phi & 0xFFFF) / 65536.0
    c = math.cos(theta)
    s = math.sin(theta)
    return x0 * c - x1 * s, x0 * s + x1 * c


def test_quadrant_exact_identities() -> None:
    rng = random.Random(42)
    for _ in range(100):
        x0 = rng.uniform(-50.0, 50.0)
        x1 = rng.uniform(-50.0, 50.0)
        x0_u, x1_u = f32_to_u32(x0), f32_to_u32(x1)
        # phi = 0 -> (x0, x1)
        assert rope_yarn_step(x0_u, x1_u, 0) == (x0_u, x1_u)
        # phi = 16384 (pi/2) -> (-x1, x0)
        y0, y1 = rope_yarn_step(x0_u, x1_u, 16384)
        assert (y0, y1) == (x1_u ^ 0x80000000, x0_u)
        # phi = 32768 (pi) -> (-x0, -x1)
        y0, y1 = rope_yarn_step(x0_u, x1_u, 32768)
        assert (y0, y1) == (x0_u ^ 0x80000000, x1_u ^ 0x80000000)
        # phi = 49152 (3pi/2) -> (x1, -x0)
        y0, y1 = rope_yarn_step(x0_u, x1_u, 49152)
        assert (y0, y1) == (x1_u, x0_u ^ 0x80000000)


def test_sincos_lut_accuracy() -> None:
    max_err = 0.0
    for phi in range(0, 65536, 7):
        cm, cn, sm, sn = sincos_q16(phi)
        c_hw = (-cm if cn else cm) / 65536.0
        s_hw = (-sm if sn else sm) / 65536.0
        theta = 2.0 * math.pi * phi / 65536.0
        max_err = max(max_err, abs(c_hw - math.cos(theta)), abs(s_hw - math.sin(theta)))
    assert max_err < 1e-4, f"max trig err {max_err}"


def test_accuracy_vs_fp64_and_yarn() -> None:
    inv_freqs = yarn_inv_freq(head_dim=64)
    rng = random.Random(1234)
    sq_err = 0.0
    sq_ref = 0.0
    for pos in [0, 1, 17, 511, 4096, 32768, 131071]:
        for d_pair in range(len(inv_freqs)):
            phi = yarn_phase_u16(pos, inv_freqs[d_pair])
            x0 = u32_to_f32(f32_to_u32(rng.gauss(0.0, 3.0)))
            x1 = u32_to_f32(f32_to_u32(rng.gauss(0.0, 3.0)))
            y0_u, y1_u = rope_yarn_step(f32_to_u32(x0), f32_to_u32(x1), phi)
            y0_hw, y1_hw = u32_to_f32(y0_u), u32_to_f32(y1_u)
            y0_ref, y1_ref = _fp64_rope(x0, x1, phi)
            sq_err += (y0_hw - y0_ref) ** 2 + (y1_hw - y1_ref) ** 2
            sq_ref += y0_ref ** 2 + y1_ref ** 2
    rel_rmse = math.sqrt(sq_err / sq_ref)
    assert rel_rmse < 5e-5, f"rel_rmse={rel_rmse}"


def test_special_and_edge_cases() -> None:
    # Zeros and subnormals flush to +0
    assert rope_yarn_step(0x80000000, 0x00000001, 12345) == (0, 0)
    # NaN / Inf propagate QNAN_U32
    assert rope_yarn_step(0x7F800000, f32_to_u32(1.0), 100) == (QNAN_U32, QNAN_U32)
    assert rope_yarn_step(f32_to_u32(1.0), 0x7FC00001, 100) == (QNAN_U32, QNAN_U32)
    # Overflow -> QNAN_U32
    huge = f32_to_u32(3.4e38)
    y0, y1 = rope_yarn_step(huge, huge, 8192)  # pi/4: (x0-x1)/sqrt(2), (x0+x1)/sqrt(2)
    assert y1 == QNAN_U32
