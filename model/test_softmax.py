"""Unit tests for model/softmax.py against emu/gpt_oss_asic_emu.py."""
from __future__ import annotations

import math
import random

import numpy as np

from emu.gpt_oss_asic_emu import hw_moe_router_topk, hw_online_softmax_with_sink
from model.softmax import (
    ONE_F32,
    PINF_U32,
    QNAN_U32,
    OnlineSoftmaxSinkModel,
    exp_neg_pwl64,
    f32_to_u32,
    fp32_add_ftz,
    fp32_mul_ftz,
    rcp_lut_nr2,
    u32_to_f32,
)


def test_exp_and_rcp_accuracy() -> None:
    rng = random.Random(101)
    max_exp_err = 0.0
    for _ in range(1000):
        d = -rng.uniform(0.0, 16.0)
        got = u32_to_f32(exp_neg_pwl64(f32_to_u32(d)))
        ref = math.exp(d)
        max_exp_err = max(max_exp_err, abs(got - ref))
    assert max_exp_err < 1e-4, f"max exp err {max_exp_err}"

    assert exp_neg_pwl64(0) == ONE_F32
    assert exp_neg_pwl64(0x80000000) == ONE_F32
    assert exp_neg_pwl64(f32_to_u32(-100.0)) == 0

    for _ in range(500):
        x = 10.0 ** rng.uniform(-10.0, 10.0)
        got_u = rcp_lut_nr2(f32_to_u32(x))
        ref_u = f32_to_u32(float(np.float32(1.0) / np.float32(x)))
        assert abs(got_u - ref_u) <= 3, f"x={x}: got={got_u:#x} ref={ref_u:#x}"


def test_fp32_ops_basics() -> None:
    assert fp32_add_ftz(f32_to_u32(1.5), f32_to_u32(-1.5)) == 0
    assert fp32_add_ftz(f32_to_u32(3.25), f32_to_u32(1.75)) == f32_to_u32(5.0)
    assert fp32_mul_ftz(f32_to_u32(-2.5), f32_to_u32(4.0)) == f32_to_u32(-10.0)
    assert fp32_add_ftz(PINF_U32, PINF_U32 ^ 0x80000000) == QNAN_U32


def test_online_softmax_with_sink_matches_emu() -> None:
    rng = np.random.default_rng(2026)
    mdl = OnlineSoftmaxSinkModel()
    errs = []
    for sink in [-5.0, 0.0, 2.5, 12.0]:
        scores = rng.normal(0.0, 3.0, size=64).astype(np.float32)
        v = rng.normal(0.0, 1.0, size=(64, 16)).astype(np.float32)

        mdl.start(use_sink=True, sink_logit_bits=f32_to_u32(sink))
        acc = np.zeros(16, dtype=np.float32)
        for t in range(64):
            sc_old, wt, _, _ = mdl.step(f32_to_u32(float(scores[t])))
            acc = acc * np.float32(u32_to_f32(sc_old)) + np.float32(u32_to_f32(wt)) * v[t]
        inv_l = u32_to_f32(mdl.finalize())
        got = (acc * np.float32(inv_l)).astype(np.float32)
        ref = hw_online_softmax_with_sink(scores, v, sink)
        rel_rmse = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-12))
        errs.append(rel_rmse)
    assert max(errs) < 1e-4, f"max rel_rmse={max(errs)}"


def test_online_softmax_nosink_router_topk() -> None:
    rng = np.random.default_rng(77)
    mdl = OnlineSoftmaxSinkModel()
    for _ in range(50):
        logits = rng.normal(0.0, 2.0, size=32).astype(np.float32)
        idx, ref_w = hw_moe_router_topk(logits, k=4)
        top4 = logits[idx[0] if logits.ndim > 1 else idx]
        mdl.start(use_sink=False)
        ws = [1.0] * 4
        for i in range(4):
            sc_old, wt, _, _ = mdl.step(f32_to_u32(float(top4[i])))
            sc_f = u32_to_f32(sc_old)
            for j in range(i):
                ws[j] *= sc_f
            ws[i] = u32_to_f32(wt)
        inv_l = u32_to_f32(mdl.finalize())
        got_w = np.array([w * inv_l for w in ws], dtype=np.float32)
        assert np.max(np.abs(got_w - ref_w)) < 5e-5
