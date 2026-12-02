"""Standalone OCP MXFP4 and int8 reference packers + float64 GEMV reference for neon_mxdot.

Matches the on-chip byte layouts (docs/SPEC.md section 2.2) and the float64 reference
(`gemv_q_ref`) without requiring a NeonML checkout.
"""

from __future__ import annotations

import numpy as np

QBLOCK = 32

# OCP MXFP4 (gpt-oss experts). e2m1 code -> value; codes 8..15 are the negatives.
FP4_VALUES = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)


def quantize_mxfp4_checkpoint(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """fp32 [N][K] -> checkpoint layout: blocks uint8 [N][K/32][16], scales uint8 [N][K/32]."""
    n, k = w.shape
    b = w.reshape(n, k // QBLOCK, QBLOCK).astype(np.float64)
    amax = np.abs(b).max(axis=2)
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-38) / 6.0)), -127).astype(np.int64)
    e = np.clip(e, -127, 127)
    scaled = b / np.exp2(e)[..., None]
    mags = FP4_VALUES[:8].astype(np.float64)
    idx = np.abs(np.abs(scaled)[..., None] - mags).argmin(axis=-1)
    codes = (idx | np.where(scaled < 0, 8, 0)).astype(np.uint8)
    blocks = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    return blocks, (e + 127).astype(np.uint8)


def dequant_mxfp4_checkpoint(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """lut[nibble] * 2^(E-127) -> fp32 [N][K]."""
    lo = FP4_VALUES[blocks & 0x0F]
    hi = FP4_VALUES[blocks >> 4]
    vals = np.stack([lo, hi], axis=-1).reshape(*blocks.shape[:-1], QBLOCK)
    vals = vals * np.exp2(scales.astype(np.float32) - 127.0)[..., None]
    return vals.reshape(blocks.shape[0], -1).astype(np.float32)


def repack_mxfp4(blocks: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Checkpoint layout -> split-nibble order (byte j = element j low, element j+16 high)."""
    n, nb, _ = blocks.shape
    codes = np.stack([blocks & 0x0F, blocks >> 4], axis=-1).reshape(n, nb, QBLOCK)
    split = (codes[..., :16] | (codes[..., 16:] << 4)).astype(np.uint8)
    return split.reshape(n, nb * 16), np.ascontiguousarray(scales.reshape(n, nb))


def pack_mxfp4(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (codes uint8 [N][K/2], meta uint8 [N][K/32], dequant fp32 [N][K])."""
    blocks, scales = quantize_mxfp4_checkpoint(w)
    codes, meta = repack_mxfp4(blocks, scales)
    return codes, meta, dequant_mxfp4_checkpoint(blocks, scales)


def quantize_act_ref(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Activation int8 blocks: returns (q int8 [M][K], d [M][K/32], s [M][K/32]); s = d * sum(q)."""
    m, k = x.shape
    b = x.reshape(m, k // QBLOCK, QBLOCK).astype(np.float32)
    amax = np.abs(b).max(axis=2)
    d = amax / 127.0
    inv = np.where(amax > 0, 127.0 / np.where(amax > 0, amax, 1.0), 0.0)
    q = np.clip(np.rint(b * inv[..., None]), -127, 127).astype(np.int8)
    return q.reshape(m, k), d, d * q.astype(np.float64).sum(axis=2)


def gemv_q_ref(fmt: str, codes, meta, xq, xs, n: int, k: int, group: int) -> np.ndarray:
    """Exact float64 reference of the int8-dot GEMV given quantized activations.

    xq: int8 [M][K]; xs: float32 [M][K/32][2] (d, s).
    """
    if fmt != "mxfp4":
        raise ValueError(f"standalone mxfp4_ref only implements 'mxfp4', got {fmt!r}")
    nb = k // QBLOCK
    c = codes.reshape(n, nb, 16)
    q = np.concatenate([c & 0xF, c >> 4], axis=2)
    q2 = (2.0 * FP4_VALUES[q]).astype(np.int64)  # doubled e2m1 values are integers
    dw = np.exp2(meta.reshape(n, nb).astype(np.float64) - 128.0)
    xqb = xq.reshape(xq.shape[0], nb, QBLOCK).astype(np.int64)
    dot = np.einsum("nbk,mbk->mnb", q2, xqb).astype(np.float64)
    return (dw[None] * xs[:, :, 0].astype(np.float64)[:, None] * dot).sum(axis=2)
