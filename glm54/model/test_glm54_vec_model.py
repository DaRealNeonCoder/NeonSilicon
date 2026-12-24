"""Numerical checks for GLM activation and dual MX block packing."""
import math

from glm54.model.glm54_vec_simd import Op, swiglu, vector
from glm54.model.glm54_types import Mxfp8Block
from model.vec_add_fp32 import f32_to_u32 as bits, u32_to_f32 as value


def test_glm_activation():
    # Compare with the unclamped Mini activation independently of the LUT.
    for i in range(-768,769):
        g = i/64
        y = value(swiglu(bits(g),bits(1)))
        assert abs(y - g/(1+math.exp(-g))) < .001
    assert swiglu(bits(2),0) == 0
    assert swiglu(bits(12),bits(9)) == bits(108)
    assert swiglu(0x7f800001,0) == 0x7fc00000


def test_dual_scale_and_lane_order():
    a = [bits(1)]*32 + [bits(-512)]*32
    out = vector(Op.QUANT,a,[],0,[],0)
    lo = Mxfp8Block.unpack(out & ((1<<264)-1))
    hi = Mxfp8Block.unpack(out >> 264)
    assert lo == Mxfp8Block(119,int("78"*32,16))
    assert hi == Mxfp8Block(128,int("f8"*32,16))
