"""Independent nearest-neighbor binary32 to OCP MXFP8 reference."""

import math
import struct
from bisect import bisect_left

from .e4m3_mul import units
from .glm54_types import Mxfp8Block

LEVELS = [units(i) / 512 for i in range(127)]


def quantize(words):
    if len(words) != 32:
        raise ValueError("expected 32 binary32 words")
    values = struct.unpack(">32f", struct.pack(">32I", *words))
    if not all(map(math.isfinite, values)):
        return Mxfp8Block(255, int("7f" * 32, 16))
    peak = max(map(abs, values))
    scale = max(-127, math.frexp(peak)[1] - 9) if peak else -127
    payload = 0
    for i, value in enumerate(values):
        x = math.ldexp(abs(value), -scale)
        hi = min(126, bisect_left(LEVELS, x))
        code = min((max(0, hi-1), hi), key=lambda j: (abs(x-LEVELS[j]), j % 2))
        payload |= (code | ((words[i] >> 31) << 7)) << (8*i)
    return Mxfp8Block(scale+127, payload)
