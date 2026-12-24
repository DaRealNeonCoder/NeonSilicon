from glm54.model.glm54_types import Mxfp4Block, Mxfp8Block, POD_CONSTS
from glm54.model.mxdot_dual_tile import tile


def test_full_tile_independent_scales():
    rows = POD_CONSTS["tile_rows"]
    tokens = POD_CONSTS["mtp_max_tokens"]
    weights = [Mxfp4Block(127+r, int("22"*16,16)).pack() |
               (Mxfp4Block(126-r, int("aa"*16,16)).pack() << 136)
               for r in range(rows)]
    acts = [(Mxfp8Block(127+t, int("38"*32,16)).pack(),
             Mxfp8Block(128+t, int("40"*32,16)).pack()) for t in range(tokens)]
    for mask in range(1 << tokens):
        results = tile(weights, acts, False, mask)
        assert len(results) == 2*rows*mask.bit_count()
        for r in range(rows):
            for t in range(tokens):
                if mask & (1 << t):
                    assert results[r,t,0] == (32 << 18, -18+r+t)
                    assert results[r,t,1] == (-64 << 18, -18-r+t)


def test_fp8_ignores_unused_payload():
    one = Mxfp8Block(127, int("38"*32,16)).pack()
    poison = Mxfp8Block(255, 0).pack()
    assert tile([one | (255 << 264), poison], [(one, poison)], True, 1) == {
        (0,0,0): (32 << 18, -18), (1,0,0): None,
    }
