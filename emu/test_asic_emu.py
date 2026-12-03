"""Verify bit-exactness of the GPU/CPU ASIC hardware-contract emulator against neon_mxdot.

1. Proves `fma_step_hardware_f32` (exponent-lift + IEEE binary32 fmaf) matches the exact
   arbitrary-precision integer `neon_mxdot/model/mxdot_model.py:fma_step` bit-for-bit across
   50,000 adversarial corner cases (subnormal boundaries, ties-to-even, exact cancellations,
   overflows, E=255, Inf/NaN dx).
2. Proves `neon_mxdot_gemv_cpu` matches `mxdot_model.Chip` bit-for-bit at gpt-oss-20b
   hidden dimension K=2880 (nb=90) for both checkpoint nibble order and split-nibble order.
3. Measures accuracy bounds of the non-GEMV ASIC hardware-contract blocks (RMSNorm LUT+Newton,
   Clamped SwiGLU PWL, MoE Router Top-4 of 32, Online Softmax with attention sink).
"""
from __future__ import annotations

import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "neon_mxdot", "model"))

from gpt_oss_asic_emu import (  # noqa: E402
    fma_step_hardware_f32,
    hw_gpt_oss_swiglu,
    hw_moe_router_topk,
    hw_online_softmax_with_sink,
    hw_rmsnorm,
    neon_mxdot_gemv_cpu,
)
from mxdot_model import Chip, decode_reads, fma_step, gemv_stream  # noqa: E402
from mxfp4_ref import quantize_act_ref, quantize_mxfp4_checkpoint, repack_mxfp4  # noqa: E402
from vectors import fma_job  # noqa: E402


def test_fma_step_hardware_f32_bit_exact_vs_golden():
    """50,000 adversarial corner jobs: 0 bit mismatches allowed."""
    rng = random.Random(2026)
    for i in range(50_000):
        acc, dx, e, dot, kind = fma_job(rng)
        ovf = (rng.random() < 0.01)
        got = fma_step_hardware_f32(acc, ovf, dx, e, dot)
        want = fma_step(acc, ovf, dx, e, dot)
        assert got == want, (
            f"job {i} ({kind}): acc={hex(acc)} ovf={ovf} dx={hex(dx)} e={e} dot={dot} "
            f"got={got} want={want}"
        )


def test_gemv_cpu_bit_exact_gptoss_shape():
    """Real gpt-oss-20b matrix width K=2880 (nb=90): exact uint32 equality with Chip."""
    rng = np.random.default_rng(42)
    n, k = 16, 2880
    w = rng.normal(0.0, 0.02, (n, k)).astype(np.float32)
    x = rng.normal(0.0, 1.0, (1, k)).astype(np.float32)
    x[0, rng.integers(0, k, 12)] *= 25.0  # outlier activations

    blocks, scales = quantize_mxfp4_checkpoint(w)
    codes, meta = repack_mxfp4(blocks, scales)
    xq, d, _ = quantize_act_ref(x)
    dx_u32 = d[0].astype(np.float32).view(np.uint32)

    stream, _ = gemv_stream(codes, meta, xq[0], dx_u32, rows=4)
    want_bits = np.array(decode_reads(Chip(4).feed(stream), n), dtype=np.uint32)

    got_ckpt = neon_mxdot_gemv_cpu(blocks, scales, xq[0], dx_u32, split_nibble=False)
    got_split = neon_mxdot_gemv_cpu(codes.reshape(n, k // 32, 16), meta, xq[0], dx_u32, split_nibble=True)

    assert np.array_equal(got_ckpt, want_bits)
    assert np.array_equal(got_split, want_bits)


def test_hw_rmsnorm_lut_newton_accuracy():
    """8-bit LUT (256 entries) + 2 Newton steps achieves full FP32 (~1e-6) accuracy."""
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 2.0, (4, 2880)).astype(np.float32)
    w = rng.normal(1.0, 0.1, (2880,)).astype(np.float32)
    ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * w
    got = hw_rmsnorm(x, w, eps=1e-5, lut_bits=8, newton_iters=2)
    max_err = float(np.max(np.abs(got - ref)))
    assert max_err < 2e-5, f"RMSNorm max error too high: {max_err}"


def test_hw_swiglu_pwl_accuracy():
    """64-segment piecewise-linear sigmoid on [0, 10] matches exact clamped SwiGLU within 5e-3."""
    rng = np.random.default_rng(8)
    gate = rng.normal(0.0, 3.0, (2880,)).astype(np.float32)
    up = rng.normal(0.0, 3.0, (2880,)).astype(np.float32)
    g = np.minimum(gate, 7.0)
    u = np.clip(up, -7.0, 7.0)
    ref = (u + 1.0) * g * (1.0 / (1.0 + np.exp(-1.702 * g)))
    got = hw_gpt_oss_swiglu(gate, up, pwl_segments=64)
    max_err = float(np.max(np.abs(got - ref)))
    assert max_err < 5e-3, f"SwiGLU PWL max error too high: {max_err}"


def test_hw_router_and_online_softmax_sink():
    rng = np.random.default_rng(9)
    logits = rng.normal(0.0, 1.5, (32,)).astype(np.float32)
    idx, w = hw_moe_router_topk(logits, k=4)
    assert idx.shape == (4,) and np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all(np.diff(logits[idx]) <= 0)

    scores = rng.normal(0.0, 2.0, (128,)).astype(np.float32)
    v = rng.normal(0.0, 1.0, (128, 64)).astype(np.float32)
    sink = 1.25
    got = hw_online_softmax_with_sink(scores, v, sink)
    all_s = np.append(scores, sink)
    probs = np.exp(all_s - all_s.max())
    probs /= probs.sum()
    ref = (probs[:-1, None] * v).sum(axis=0)
    assert np.max(np.abs(got - ref)) < 1e-5
