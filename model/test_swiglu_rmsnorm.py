"""Unit tests for swiglu_pwl64 and rmsnorm_lut golden models."""
from __future__ import annotations

import math

import numpy as np

from model.rmsnorm import (
    PINF_U32,
    QNAN_U32,
    RmsNormModel,
    f32_to_u32,
    fp32_mul_ftz,
    rsqrt_lut_nr_step,
    u32_to_f32,
)
from model.swiglu import swiglu_fp32_ref, swiglu_pwl64_step


def test_swiglu_clamping_and_specials():
    # gate > 7 clamps to 7; up > 7 clamps to 7
    assert swiglu_pwl64_step(f32_to_u32(7.0), f32_to_u32(7.0)) == swiglu_pwl64_step(
        f32_to_u32(50.0), f32_to_u32(50.0)
    )
    # gate <= -6 -> exact +0.0
    assert swiglu_pwl64_step(f32_to_u32(-6.0), f32_to_u32(3.0)) == 0
    assert swiglu_pwl64_step(f32_to_u32(-100.0), f32_to_u32(7.0)) == 0
    # up == -1.0 -> (up + 1) == 0 -> exact +0.0
    assert swiglu_pwl64_step(f32_to_u32(3.0), f32_to_u32(-1.0)) == 0
    # NaN propagation
    assert swiglu_pwl64_step(0x7FC00001, f32_to_u32(1.0)) == QNAN_U32
    assert swiglu_pwl64_step(f32_to_u32(1.0), 0x7FC00001) == QNAN_U32


def test_swiglu_accuracy():
    rng = np.random.default_rng(123)
    g = rng.normal(0.0, 2.5, 4096).astype(np.float32)
    u = rng.normal(0.0, 2.5, 4096).astype(np.float32)
    got = np.array([u32_to_f32(swiglu_pwl64_step(f32_to_u32(float(a)), f32_to_u32(float(b)))) for a, b in zip(g, u)])
    ref = np.array([swiglu_fp32_ref(float(a), float(b)) for a, b in zip(g, u)])
    rel_rmse = float(np.sqrt(np.mean((got - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    assert rel_rmse < 1e-4


def test_rmsnorm_rsqrt_specials_and_ulp():
    assert rsqrt_lut_nr_step(0) == PINF_U32
    assert rsqrt_lut_nr_step(0x80000000) == PINF_U32
    assert rsqrt_lut_nr_step(PINF_U32) == 0
    assert rsqrt_lut_nr_step(f32_to_u32(-1.0)) == QNAN_U32
    assert rsqrt_lut_nr_step(0x7FC00001) == QNAN_U32

    rng = np.random.default_rng(99)
    xs = (10.0 ** rng.uniform(-35.0, 35.0, 2000)).astype(np.float32)
    for xv in xs:
        got = rsqrt_lut_nr_step(f32_to_u32(float(xv)))
        ref = f32_to_u32(float(1.0 / math.sqrt(float(xv))))
        assert abs(got - ref) <= 2


def test_rmsnorm_model_vector():
    mdl = RmsNormModel()
    rng = np.random.default_rng(55)
    x = rng.normal(0.0, 1.0, 256).astype(np.float32)
    w = rng.normal(1.0, 0.2, 256).astype(np.float32)
    var_eps = float(np.mean(x * x, dtype=np.float32) + np.float32(1e-5))
    mdl.op_rsqrt(f32_to_u32(var_eps))
    got = np.array([u32_to_f32(mdl.op_scale(f32_to_u32(float(a)), f32_to_u32(float(b)))) for a, b in zip(x, w)])
    ref = (x / np.sqrt(var_eps) * w).astype(np.float32)
    rel_rmse = float(np.sqrt(np.mean((got - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    assert rel_rmse < 1e-6
    # Quick FTZ mul sanity
    assert fp32_mul_ftz(f32_to_u32(1.5), f32_to_u32(-2.0)) == f32_to_u32(-3.0)
