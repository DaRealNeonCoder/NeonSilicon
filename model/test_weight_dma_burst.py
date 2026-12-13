from model.weight_dma_burst import Beat, burst_reads


def test_empty_burst():
    assert burst_reads({}.__getitem__, 32, 0, 32) == []


def test_wrap_and_width():
    memory = {(1 << 36) - 32: (1 << 256) + 7, 0: 8, 32: 9}
    assert burst_reads(memory.__getitem__, (1 << 36) - 32, 3, 32) == [
        Beat((1 << 36) - 32, 7, False),
        Beat(0, 8, False),
        Beat(32, 9, True),
    ]


def test_repeat_address():
    assert burst_reads(lambda a: a, 23, 2, 0) == [
        Beat(23, 23, False), Beat(23, 23, True)
    ]
