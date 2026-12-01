"""Stimulus generators shared by the model tests and the cocotb testbenches.

`fma_job` is biased toward the FMA corners listed in SPEC section 7: rounding ties,
deep cancellation, every exponent-gap range, overflow on rounding, flush to zero and
the special inputs. Everything is driven by a `random.Random` so a seed replays a run.
"""
from __future__ import annotations

import random

from mxdot_model import round_rne, unpack_normal

MAX_DOT = 49152


def rand_normal(rng: random.Random, emin: int = 1, emax: int = 254, sign: int | None = None) -> int:
    s = rng.getrandbits(1) if sign is None else sign
    return (s << 31) | (rng.randint(emin, emax) << 23) | rng.getrandbits(23)


def rand_dot(rng: random.Random) -> int:
    k = rng.random()
    if k < 0.1:
        return rng.choice([0, 1, -1, MAX_DOT, -MAX_DOT, 2, -2, 3, -3])
    if k < 0.3:
        return rng.randint(-64, 64) or 1
    if k < 0.5:
        sh = rng.randint(0, 15)
        return rng.choice([1, -1]) * (1 << sh)
    return rng.randint(-MAX_DOT, MAX_DOT) or -7


def _scale_for(rng: random.Random, es: int) -> tuple[int, int] | None:
    """Pick (dx exponent field, E) with ex + E - 128 == es, both in range."""
    lo = max(1, es - 127)          # E = es - ex + 128 <= 255  ->  ex >= es - 127
    hi = min(254, es + 128)        # E >= 0                     ->  ex <= es + 128
    if lo > hi:
        return None
    ex = rng.randint(lo, hi)
    return ex, es - ex + 128


def _cancel(rng: random.Random, emin: int, emax: int):
    """|dot| = 2^k and a dx significand close to acc's, opposite signs: leaves a few bits.
    Near the bottom of the exponent range the result falls below the normal range (flush)."""
    a = rand_normal(rng, emin, emax)
    sa, ma, ea_lsb = unpack_normal(a)
    ea = ea_lsb + 150
    k = rng.randint(0, 15)
    es = ea - k
    ex_e = _scale_for(rng, es) if es >= 1 else None
    if ex_e is None:
        return None
    ex, e = ex_e
    flip = rng.getrandbits(rng.randint(0, 23)) if rng.random() > 0.1 else 0
    mx = ma ^ flip
    dot_neg = rng.getrandbits(1)
    dx_sign = (1 - sa) ^ dot_neg
    dx = (dx_sign << 31) | (ex << 23) | (mx & 0x7FFFFF)
    dot = -(1 << k) if dot_neg else (1 << k)
    return a, dx, e, dot, "cancel"


def fma_job(rng: random.Random) -> tuple[int, int, int, int, str]:
    """(acc bits, dx bits, E, dot, kind). acc is always +0 or normal (the accumulator invariant)."""
    kind = rng.choices(
        ["random", "typical", "tie", "cancel", "cancel_wide", "gap", "ovf", "flush", "special", "acc_zero"],
        weights=[20, 20, 12, 10, 10, 10, 5, 5, 4, 4])[0]

    if kind == "random":
        acc = rand_normal(rng) if rng.random() > 0.05 else 0
        return acc, rand_normal(rng), rng.randint(0, 255), rand_dot(rng), kind

    if kind == "typical":  # gpt-oss-like magnitudes: |y| ~ 1, d ~ 2^-7, E ~ 2^-8..2^0 range
        acc = rand_normal(rng, 100, 140) if rng.random() > 0.1 else 0
        return acc, rand_normal(rng, 112, 125), rng.randint(115, 130), rand_dot(rng), kind

    if kind == "acc_zero":
        return 0, rand_normal(rng, 60, 200), rng.randint(60, 200), rand_dot(rng), kind

    if kind == "tie":
        # dx = +-1.0, term = dot * 2^(es - 127); es = ea - 24 puts an odd dot exactly on half an ulp.
        ea = rng.randint(26, 254)
        acc = rand_normal(rng, ea, ea)
        es = ea - 24
        ex_e = _scale_for(rng, es)
        if ex_e is None:
            return fma_job(rng)
        ex, e = ex_e
        dx = (rng.getrandbits(1) << 31) | (ex << 23)
        # scale 2^(E-128) * 2^(ex-127) = 2^(es-127), so the significand is exactly 1.0.
        dot = rng.choice([1, -1]) * (2 * rng.randint(0, 16383) + 1)
        return acc, dx, e, dot, kind

    if kind == "cancel":
        return _cancel(rng, 30, 230) or fma_job(rng)

    if kind == "cancel_wide":
        # acc = -round(term): the exact sum is the rounding residual of a 40-bit product.
        dot = rng.randint(1, MAX_DOT) * rng.choice([1, -1])
        dx = rand_normal(rng, 100, 150)
        e = rng.randint(100, 150)
        es = ((dx >> 23) & 0xFF) + e - 128
        mx = (dx & 0x7FFFFF) | 0x800000
        t_neg = (dx >> 31) ^ (1 if dot < 0 else 0)
        r = round_rne(bool(t_neg), abs(dot) * mx, es - 150)
        if not r:
            return fma_job(rng)
        if rng.random() < 0.5:
            r ^= rng.getrandbits(2)  # off by up to 3 ulps
        return r ^ 0x80000000, dx, e, dot, kind

    if kind == "gap":
        # term far above or below acc, every gap range.
        acc = rand_normal(rng, 60, 200)
        ea = (acc >> 23) & 0xFF
        gap = rng.choice([0, 1, 2, 3, 22, 23, 24, 25, 26, 40, 41, 42, 43, 44, 48, 60, 100, 200])
        dot = rand_dot(rng)
        tb = abs(dot).bit_length() - 1 + 23   # term MSB above its LSB exponent
        # want term MSB = ea_msb +- gap, ea_msb = (ea - 150) + 23, term MSB = es - 150 + tb
        target = (ea - 150 + 23) + (gap if rng.random() < 0.5 else -gap)
        es = target - tb + 150
        if not 1 <= es <= 254:
            return fma_job(rng)
        ex, e = _scale_for(rng, es) or (None, None)
        if ex is None:
            return fma_job(rng)
        dx = (rng.getrandbits(1) << 31) | (ex << 23) | rng.getrandbits(23)
        return acc, dx, e, dot, kind

    if kind == "ovf":
        if rng.random() < 0.5:  # rounding overflow: max normal + half an ulp, odd significand
            acc = 0x7F7FFFFF | (rng.getrandbits(1) << 31)
            es = 254 - 24
            ex, e = _scale_for(rng, es)
            dx = ((acc >> 31) << 31) | (ex << 23)
            return acc, dx, e, 1, kind
        acc = rand_normal(rng, 240, 254)
        return acc, rand_normal(rng, 200, 254), rng.randint(150, 255), rand_dot(rng), kind

    if kind == "flush":
        if rng.random() < 0.5:
            j = _cancel(rng, 1, 12)
            if j:
                return j[:4] + ("flush",)
        acc = rand_normal(rng, 1, 30)
        es = rng.randint(1, 30)
        ex, e = _scale_for(rng, es)
        dx = (rng.getrandbits(1) << 31) | (ex << 23) | rng.getrandbits(23)
        return acc, dx, e, rand_dot(rng), kind

    # special inputs
    acc = rand_normal(rng) if rng.random() > 0.2 else 0
    c = rng.randint(0, 5)
    if c == 0:
        dx = rng.getrandbits(1) << 31                                  # +-0
    elif c == 1:
        dx = (rng.getrandbits(1) << 31) | rng.randint(1, 0x7FFFFF)     # subnormal
    elif c == 2:
        dx = (rng.getrandbits(1) << 31) | 0x7F800000                   # Inf
    elif c == 3:
        dx = 0x7F800000 | rng.randint(1, 0x7FFFFF)                     # NaN
    else:
        dx = rand_normal(rng)
    e = rng.choice([0, 1, 127, 128, 254, 255, rng.randint(0, 255)])
    return acc, dx, e, rand_dot(rng), kind


def rand_block(rng: random.Random, rows: int) -> tuple[int, list[int], list[tuple[int, bytes]]]:
    """Random BLOCK contents: (dx bits, xq, [(E, codes)] * rows), mostly in the realistic range."""
    if rng.random() < 0.9:
        dx = rand_normal(rng, 110, 126, sign=0)
    else:
        dx = rand_normal(rng)
    k = rng.random()
    if k < 0.1:
        xq = [rng.choice([-128, 127, -127, 0, 1, -1]) for _ in range(32)]
    else:
        xq = [rng.randint(-127, 127) for _ in range(32)]
    rr = []
    for _ in range(rows):
        e = rng.randint(115, 130) if rng.random() < 0.9 else rng.randint(0, 255)
        if rng.random() < 0.1:
            codes = bytes([rng.choice([0x77, 0xFF, 0x00, 0x88, 0x7F, 0xF7])] * 16)
        else:
            codes = bytes(rng.getrandbits(8) for _ in range(16))
        rr.append((e, codes))
    return dx, xq, rr
