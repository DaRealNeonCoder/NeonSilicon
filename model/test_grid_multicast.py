"""Protocol examples for the multicast reference model."""
import pytest

from model.grid_multicast import GridMulticast


@pytest.mark.parametrize("count", [1, 2, 4])
def test_join_waits_for_every_reader(count):
    join = GridMulticast(count)
    full = (1 << count) - 1
    for mask in range(full):
        # Invalid lanes carry unrelated addresses.
        addrs = [0 if mask & (1 << i) else i + 1 for i in range(count)]
        assert join.step(True, mask, addrs, True) == (0, False, addrs[0], False)

    addr = (1 << 38) - 1
    for _ in range(3):
        assert join.step(True, full, [addr] * count, False) == (0, True, addr, False)
    assert join.step(True, full, [addr] * count, True) == (full, True, addr, False)
    assert join.step(True, full, [0] * count, True) == (full, True, 0, False)


@pytest.mark.parametrize("ready", [False, True])
def test_conflict_blocks_immediately_and_latches_until_reset(ready):
    join = GridMulticast(4)
    conflict = [0, 0, 0, 1 << 37]
    assert join.step(True, 15, conflict, ready) == (0, False, 0, False)
    assert join.step(True, 0, [0] * 4, True) == (0, False, 0, True)
    assert join.step(True, 15, [0] * 4, True) == (0, False, 0, True)
    join.step(False, 15, conflict, True)
    assert join.step(True, 15, [0] * 4, True) == (15, True, 0, False)
