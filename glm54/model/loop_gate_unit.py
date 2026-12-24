"""Independently round all three binary32 operations of the loop update."""

from model.vec_add_fp32 import (QNAN_U32, f32_to_u32, fp32_add_u32,
                               is_nan_u32, u32_to_f32)


def gate(x, h, beta):
    delta = fp32_add_u32(h, x ^ 0x80000000)
    # Binary64 holds the exact product of two finite binary32 operands.
    product = f32_to_u32(u32_to_f32(beta) * u32_to_f32(delta))
    return fp32_add_u32(x, QNAN_U32 if is_nan_u32(product) else product)
