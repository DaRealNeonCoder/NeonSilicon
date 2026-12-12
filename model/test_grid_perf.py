"""The schedule must pay for the same global traffic at both cluster counts."""
import pytest

from tools.grid_perf import Grid, rate, schedule


@pytest.mark.parametrize("batch", [64, 128])
def test_traffic_and_bandwidth(batch):
    single = schedule(batch, 512, Grid())
    dual = schedule(batch, 512, Grid(clusters=2))
    assert single.kv_bytes == dual.kv_bytes == batch * 12 * (129 + 513) * 1024
    assert single.weight_bytes == dual.weight_bytes
    # All projections use 3072-row stripes. Include the padded LM head.
    assert single.weight_bytes == ((24 * (2*90 + 128 + 32*3*90) + 66*90) * 3072 * 17)
    for step in (single, dual):
        assert step.cycles >= (step.weight_bytes + step.kv_bytes) * 1.5 / 4224
    assert dual.cycles < single.cycles
    assert rate(batch, 512, Grid(clusters=2, ghz=0.436))[0] < rate(batch, 512, Grid(clusters=2))[0]


def test_full_attention_scales_with_context():
    short = schedule(128, 128, Grid())
    long = schedule(128, 4096, Grid())
    assert short.projection == long.projection
    assert short.kv_bytes < long.kv_bytes
    assert short.attention < long.attention
