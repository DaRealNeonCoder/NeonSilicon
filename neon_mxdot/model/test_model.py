"""Tests of the golden model (SPEC section 7, V1).

1. The rounding and FMA functions against an independent implementation on fractions.Fraction.
2. The e2m1 table and block dot against the engine's numpy helpers.
3. V1: whole-matrix results against the engine's float64 reference gemv_q_ref, within the
   rounding bound of SPEC section 2.4, at gpt-oss shapes.
4. The command protocol.

Run: python -m pytest neon_mxdot/model -q   (from the NeonSilicon root)
"""
from __future__ import annotations

import os
import random
import struct
import sys
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from engine_path import load_mxfp4_ref  # noqa: E402

lf = load_mxfp4_ref()  # noqa: E402  (bundled mxfp4_ref, or NEONML_TESTS override)
from mxdot_model import (  # noqa: E402
    QNAN, Chip, block_dot, decode_reads, e2m1_value, f32_bits, fma_classify, fma_step,
    frame_block, gemv_stream, round_rne, OP_CLEAR, OP_ID, OP_READ, OP_STATUS, OP_BIST)
from vectors import fma_job, rand_block  # noqa: E402

TWO = Fraction(2)


# ----------------------------------------------------------------------------- independent reference

def frac_of(bits: int) -> Fraction:
    """Exact value of a +0 / normal fp32 bit pattern."""
    if bits & 0x7FFFFFFF == 0:
        return Fraction(0)
    be = (bits >> 23) & 0xFF
    assert 1 <= be <= 254
    v = Fraction((bits & 0x7FFFFF) | 0x800000) * TWO ** (be - 150)
    return -v if bits >> 31 else v


def ref_round(x: Fraction) -> int | None:
    """Round an exact value to fp32 by SPEC 2.3, written differently from round_rne."""
    if x == 0:
        return 0
    neg, a = x < 0, abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length() - 24
    while a / TWO ** e >= 2 ** 24:
        e += 1
    while a / TWO ** e < 2 ** 23:
        e -= 1
    q = round(a / TWO ** e)  # Fraction.__round__ is half to even
    if q == 2 ** 24:
        q //= 2
        e += 1
    biased = e + 150
    if biased >= 255:
        return None
    if biased <= 0:
        return 0
    return (int(neg) << 31) | (biased << 23) | (q - 2 ** 23)


def ref_fma(acc: int, dx: int, e: int, dot: int) -> tuple[int, bool]:
    if dot == 0:
        return acc, False
    ex = (dx >> 23) & 0xFF
    if ex == 0:
        return acc, False
    if ex == 255:
        return acc, True
    if not 1 <= ex + e - 128 <= 254:
        return acc, ex + e - 128 >= 255
    scale = TWO ** (e - 128) * frac_of(dx)
    r = ref_round(frac_of(acc) + scale * dot)
    return (acc, True) if r is None else (r, False)


# ----------------------------------------------------------------------------- 1. arithmetic

def test_round_rne_random_and_ties():
    rng = random.Random(1)
    for i in range(20000):
        if i % 3 == 0:  # exact ties: odd * 2^k + 2^(k-1) style
            k = rng.randint(1, 40)
            mag = ((rng.getrandbits(24) | (1 << 23)) << k) | (1 << (k - 1))
        else:
            mag = rng.getrandbits(rng.randint(1, 64)) or 1
        exp2 = rng.randint(-250, 200)
        neg = bool(rng.getrandbits(1))
        x = Fraction(mag) * TWO ** exp2
        assert round_rne(neg, mag, exp2) == ref_round(-x if neg else x), (neg, mag, exp2)


def test_fma_step_matches_fraction_reference():
    rng = random.Random(2)
    kinds = Counter()
    for _ in range(40000):
        acc, dx, e, dot, kind = fma_job(rng)
        kinds[kind] += 1
        assert fma_step(acc, False, dx, e, dot) == ref_fma(acc, dx, e, dot), (hex(acc), hex(dx), e, dot, kind)
    assert len(kinds) == 10


def test_fma_uarch_matches_golden():
    """The RTL's algorithm (model/fma_uarch.py, same steps and widths) gives fma_step's answer."""
    from fma_uarch import fma_uarch
    rng = random.Random(6)
    for _ in range(100000):
        acc, dx, e, dot, kind = fma_job(rng)
        ovf = rng.random() < 0.01
        assert fma_uarch(acc, ovf, dx, e, dot) == fma_step(acc, ovf, dx, e, dot), \
            (hex(acc), ovf, hex(dx), e, dot, kind)


def test_fma_corner_coverage_reachable():
    """The generator reaches every functional coverage bin of the FMA (SPEC section 7)."""
    rng = random.Random(3)
    seen = Counter()
    for _ in range(40000):
        acc, dx, e, dot, _ = fma_job(rng)
        c = fma_classify(acc, dx, e, dot)
        seen[c["path"]] += 1
        if "round" in c:
            seen[("round", c["round"])] += 1
            seen[("gap", c["path"], c["gap"])] += 1
            seen[("result", c["result"])] += 1
    for p in ["dot_zero", "dx_flush", "dx_special", "scale_flush", "scale_ovf", "add", "sub", "cancel_zero", "acc_zero"]:
        assert seen[p] > 0, p
    for r in ["exact", "down", "up", "tie_even", "tie_odd"]:
        assert seen[("round", r)] > 0, r
    for op in ["add", "sub"]:
        for g in ["0", "1", "2-23", "24-41", "42+"]:
            assert seen[("gap", op, g)] > 0, (op, g)
    for res in ["normal", "ovf", "flush"]:
        assert seen[("result", res)] > 0, res


def test_overflow_is_sticky_and_reads_nan():
    chip = Chip(rows=1)
    dx = f32_bits(2.0 ** 100)
    blk = frame_block(dx, [127] * 32, [(255, bytes([0x77] * 16))])  # 2^127 * 2^100 * dot: overflow
    resp = chip.feed(bytes([OP_CLEAR]) + blk + bytes([OP_READ]))
    assert struct.unpack("<I", resp)[0] == QNAN
    resp = chip.feed(frame_block(f32_bits(1.0), [1] * 32, [(128, bytes([0x22] * 16))]) + bytes([OP_READ]))
    assert struct.unpack("<I", resp)[0] == QNAN  # still overflowed
    resp = chip.feed(bytes([OP_CLEAR, OP_READ]))
    assert struct.unpack("<I", resp)[0] == 0


# ----------------------------------------------------------------------------- 2. engine formats

def test_e2m1_table_matches_engine():
    for c in range(16):
        assert e2m1_value(c) == int(2 * lf.FP4_VALUES[c])


def test_block_dot_matches_numpy():
    rng = np.random.default_rng(4)
    for _ in range(2000):
        codes = rng.integers(0, 256, 16, dtype=np.uint8)
        xq = rng.integers(-128, 128, 32)
        q = np.concatenate([codes & 0xF, codes >> 4])
        want = int((2 * lf.FP4_VALUES[q]).astype(np.int64) @ xq)
        assert block_dot(bytes(codes), [int(v) for v in xq]) == want
    assert block_dot(bytes([0x77] * 16), [-128] * 32) == -49152
    assert block_dot(bytes([0xFF] * 16), [-128] * 32) == 49152


# ----------------------------------------------------------------------------- 3. V1 vs gemv_q_ref

def run_v1(n: int, k: int, rows: int, seed: int, outliers: bool) -> float:
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.02, (n, k)).astype(np.float32)
    x = rng.normal(0.0, 1.0, (1, k)).astype(np.float32)
    if outliers:
        x[0, rng.integers(0, k, 8)] *= 30.0
    codes, meta, _ = lf.pack_mxfp4(w)
    xq, d, s = lf.quantize_act_ref(x)
    xs = np.stack([d, s.astype(np.float32)], axis=-1).astype(np.float32)
    ref = lf.gemv_q_ref("mxfp4", codes, meta, xq, xs, n, k, 32)[0]

    dx_bits = d[0].astype(np.float32).view(np.uint32)
    stream, groups = gemv_stream(codes, meta, xq[0], dx_bits, rows)
    chip = Chip(rows)
    resp = chip.feed(stream)
    assert len(resp) == 4 * rows * groups
    y = np.array(decode_reads(resp, n), dtype=np.uint32).view(np.float32).astype(np.float64)

    # SPEC 2.4: |y - ref| <= nb * 2^-24 * sum_b |term_b|
    nb = k // 32
    c = codes.reshape(n, nb, 16)
    q = np.concatenate([c & 0xF, c >> 4], axis=2)
    dot = np.einsum("nbk,bk->nb", (2 * lf.FP4_VALUES[q]).astype(np.int64),
                    xq[0].reshape(nb, 32).astype(np.int64)).astype(np.float64)
    terms = np.exp2(meta.astype(np.float64) - 128.0) * d[0].astype(np.float64)[None] * dot
    bound = nb * 2.0 ** -24 * np.abs(terms).sum(axis=1)
    err = np.abs(y - ref)
    assert np.all(err <= bound), (err.max(), bound.min())
    return float((err / np.maximum(bound, 1e-300)).max())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v1_gptoss_shape(seed):
    """gpt-oss hidden size: K = 2880 (nb = 90). 10 rows so the last group of 4 is padded."""
    run_v1(10, 2880, 4, seed, outliers=bool(seed % 2))


@pytest.mark.parametrize("rows", [1, 2, 3, 7])
def test_v1_other_row_counts(rows):
    run_v1(9, 256, rows, 10 + rows, outliers=True)


# ----------------------------------------------------------------------------- 4. protocol

def test_protocol_id_status_unknown_ops():
    chip = Chip(rows=4)
    assert chip.feed(bytes([OP_ID])) == b"MXD1\x04"
    assert chip.feed(bytes([OP_STATUS])) == b"\x00"
    assert chip.feed(bytes([0x7E, 0x11, OP_STATUS])) == b"\x80"      # unknown ops set the error bit
    assert chip.feed(bytes([OP_STATUS])) == b"\x00"                   # STATUS cleared it


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7])
def test_protocol_bist(rows):
    chip = Chip(rows=rows)
    assert not chip.bist_pass
    assert chip.feed(bytes([OP_BIST, OP_STATUS])) == b"\x01\x00"
    assert chip.bist_pass


def test_protocol_frames_split_across_feeds():
    rng = random.Random(5)
    rows = 3
    whole, parts = Chip(rows), Chip(rows)
    stream = bytes([OP_CLEAR])
    for _ in range(6):
        stream += frame_block(*rand_block(rng, rows))
    stream += bytes([OP_READ, OP_STATUS])
    want = whole.feed(stream)
    got = bytearray()
    i = 0
    while i < len(stream):
        n = rng.randint(1, 40)
        got += parts.feed(stream[i:i + n])
        i += n
    assert bytes(got) == want
