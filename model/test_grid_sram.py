"""Regression tests for new fabric configurations."""
import pytest

from tools.grid_perf import Grid, rate, schedule


@pytest.mark.parametrize("batch", [64, 128])
def test_same_workload(batch):
    base, hbm, sram, wide = [
        schedule(batch, 2048, Grid(clusters=c, engines=16, sram=resident, fast_io=fast))
        for c, resident, fast in [(2, False, False), (2, False, True),
                                  (2, True, True), (4, True, True)]
    ]
    for s in (hbm, sram, wide):
        assert s.weight_bytes == base.weight_bytes == 662076*17408
        assert s.kv_bytes == base.kv_bytes
    assert wide.cycles < sram.cycles < hbm.cycles < base.cycles
    assert sram.projection >= sram.weight_bytes // 17408
    assert sram.attention >= sram.kv_bytes // 2048
    assert sram.vector == hbm.vector < base.vector


def test_physical_capacity():
    g = Grid(clusters=4, engines=16, sram=True, fast_io=True)
    assert rate(64, 4096, g)[0] > 0
    with pytest.raises(ValueError):
        schedule(128, 2049, g)
    with pytest.raises(ValueError):
        schedule(128, 512, Grid(clusters=4))
    assert schedule(128, 4096, Grid(sram=True, pages=32768)).kv_bytes > 0
