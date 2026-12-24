"""One DSA index head. Blocks are ordered least significant first."""
import math

from model.vec_add_fp32 import f32_to_u32, fp32_add_u32, is_nan_u32
from model.rmsnorm import fp32_mul_ftz
from .glm54_types import DsaIndexEntry
from .mxdot_dual_row import dot


def block_score(pair):
    # A 42-bit integer times a power of two is exact in binary64 here.
    return 0x7fc00000 if pair is None else f32_to_u32(math.ldexp(*pair))


def index_score(query, key, weight, addr):
    if len(query) != len(key) or len(query) not in (1, 4):
        raise ValueError("expected one or four matching MXFP8 blocks")
    blocks = [block_score(dot(a, b, True)) for a, b in zip(query, key)]
    blocks.extend([0] * (4 - len(blocks)))
    a, b, c, d = blocks
    total = fp32_add_u32(fp32_add_u32(a, b), fp32_add_u32(c, d))
    relu = 0x7fc00000 if is_nan_u32(total) else (0 if total >> 31 else total)
    score = fp32_mul_ftz(relu, weight)
    invalid = is_nan_u32(score)
    bf16 = 0x7fc0 if invalid else (score + 0x7fff + ((score >> 16) & 1)) >> 16
    return score, DsaIndexEntry(int(not invalid), bf16, addr).pack()
