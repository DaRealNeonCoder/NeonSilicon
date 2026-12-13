"""Transaction-level reference for a strided burst read, independent of FIFO timing."""

from collections.abc import Callable
from typing import NamedTuple


class Beat(NamedTuple):
    addr: int
    data: int
    last: bool


def burst_reads(
    read: Callable[[int], int], base: int, count: int, stride: int,
    *, addr_width: int = 36, data_width: int = 256,
) -> list[Beat]:
    """Return the ordered requests and corresponding output beats, with bus wrap."""
    result = []
    for i in range(count):
        addr = (base + i * stride) % (1 << addr_width)
        result.append(Beat(addr, read(addr) % (1 << data_width), i == count - 1))
    return result
