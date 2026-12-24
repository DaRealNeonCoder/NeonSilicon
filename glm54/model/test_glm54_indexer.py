from glm54.model.dsa_lightning_indexer import index_score, block_score


def test_index_head():
    one = (127 << 256) | int("38"*32, 16)
    neg = (127 << 256) | int("b8"*32, 16)
    assert index_score([one], [one], 0x3f800000, 32767) == (0x42000000, 0xa1007fff)
    assert index_score([one]*4, [one, neg, neg, one], 0x3f800000, 0) == (0, 1 << 31)
    assert index_score([one], [one], 0xbf800000, 1) == (0xc2000000, 0xe1000001)
    assert index_score([one], [255 << 256], 0, 1) == (0x7fc00000, 0x3fe00001)
    for weight, bf in [(0x3f808000, 0x4200), (0x3f818000, 0x4202)]:
        assert index_score([one], [one], weight, 0)[1] == (1 << 31) | (bf << 15)


def test_exact_rounding():
    assert block_score((1, -150)) == 0
    assert block_score((-3, -150)) == 0x80000002
    assert block_score(((1 << 24)-1, -150)) == 0x00800000
    assert block_score(((1 << 25)-1, 103)) == 0x7f800000
