"""Bit-level reference for GLM-5.4 vector writeback."""
from enum import IntEnum

from model.rmsnorm import fp32_mul_ftz
from model.rope import rope_yarn_step
from model.swiglu import PWL_VAL_ROM, PWL_DELTA_ROM
from model.vec_add_fp32 import fp32_add_u32, u32_to_f32, f32_to_u32
from .act_quant_mxfp8 import quantize
from .loop_gate_unit import gate


class Op(IntEnum):
    ADD = 0
    NORM = 1
    SWIGLU = 2
    ROPE = 3
    GATE = 4
    QUANT = 5


def swiglu(a, b):
    if (a & 0x7fffffff) >= 0x41200000:
        p = 65536
    else:
        q14 = int(abs(u32_to_f32(a))*16384)
        index, frac = divmod((q14*26214) >> 16, 1024)
        p = PWL_VAL_ROM[index] + (PWL_DELTA_ROM[index]*frac + 512)//1024
    sig = f32_to_u32((65536-p if a >> 31 else p)/65536)
    return fp32_mul_ftz(fp32_mul_ftz(a,sig),b)


def pack(words, width=32):
    return sum(word << (width*i) for i, word in enumerate(words))


def vector(op, a, b, beta, phi, inv_rms):
    if op == Op.QUANT:
        blocks = [quantize((a[i:i+32]+[0]*32)[:32]).pack() for i in range(0,len(a),32)]
        return pack(blocks,264)
    if op == Op.ROPE:
        pairs = (rope_yarn_step(x,y,p) for x,y,p in zip(a[::2],a[1::2],phi,strict=True))
        return pack(v for pair in pairs for v in pair)
    fn = {
        Op.ADD: fp32_add_u32,
        Op.NORM: lambda x,w: fp32_mul_ftz(fp32_mul_ftz(x,w),inv_rms),
        Op.SWIGLU: swiglu,
        Op.GATE: lambda x,h: gate(x,h,beta),
    }[op]
    return pack(fn(x,y) for x,y in zip(a,b,strict=True))
