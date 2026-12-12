"""Reference for NeonGrid's integer KV boundary and grouped attention."""
from struct import pack, unpack

from model.softmax import OnlineSoftmaxSinkModel


def int8_kv(x: int) -> int:
    mag = (abs(x) + 4) // 8
    return min(127, max(-128, -mag if x < 0 else mag))


def fp32(x: float) -> int:
    return unpack("<I", pack("<f", x))[0]


def q24(bits: int) -> int:
    return int(unpack("<f", pack("<I", bits))[0] * (1 << 24))


def attention(query, keys, values, sinks):
    """Inputs indexed by query head or [position][KV head], outputs in Q8.8."""
    group = len(query) // len(keys[0])
    result = []
    for h, q in enumerate(query):
        softmax = OnlineSoftmaxSinkModel()
        softmax.start(True, sinks[h])
        acc = [0] * 64
        for k, v in zip(keys, values, strict=True):
            dot = sum(a * b for a, b in zip(q, k[h // group], strict=True))
            scale, weight, _, _ = softmax.step(fp32(dot / 8192))
            acc = [(a * q24(scale) >> 24) + b * q24(weight)
                   for a, b in zip(acc, v[h // group], strict=True)]
        inv = q24(softmax.finalize())
        result.append([(a * inv) >> 45 for a in acc])
    return result
