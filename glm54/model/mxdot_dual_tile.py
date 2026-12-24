"""Functional reference for one accepted stationary tile issue."""

from .glm54_types import Mxfp4Block, Mxfp8Block
from .mxdot_dual_row import dot


def tile(weights, activations, fp8, mask):
    """Return active (row, token, block) -> (sum, exponent) or None for NaN."""
    results = {}
    for row, packed in enumerate(weights):
        if fp8:
            blocks = [packed & ((1 << Mxfp8Block.WIDTH)-1)]
        else:
            blocks = []
            for offset in (0, Mxfp4Block.WIDTH):
                w = Mxfp4Block.unpack((packed >> offset) & ((1 << Mxfp4Block.WIDTH)-1))
                blocks.append(Mxfp8Block(w.scale_e8m0, w.elems).pack())
        for token, acts in enumerate(activations):
            if mask & (1 << token):
                for block, weight in enumerate(blocks):
                    results[row, token, block] = dot(acts[block], weight, fp8)
    return results
