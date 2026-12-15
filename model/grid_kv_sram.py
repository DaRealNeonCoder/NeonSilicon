"""Cycle-accurate golden model for the 8-head paged KV SRAM (grid_kv_sram)."""

from collections.abc import Sequence
from typing import NamedTuple

_HEAD_MASK = (1 << 512) - 1
_KV_MASK = (1 << 8192) - 1
_ADDR_MASK = (1 << 38) - 1


class Outputs(NamedTuple):
    lookup_stall: int
    valid: tuple[int, ...]
    keys: int
    values: int


class GridKvSram:
    """1-cycle lookup-pipelined, 8-head KV SRAM with single-entry output hold."""

    def __init__(self, engines: int = 16, pages: int = 8192):
        if engines < 2:
            raise ValueError("engines must be at least 2")
        if pages < 0:
            raise ValueError("pages must be non-negative")
        self.engines = engines
        self.pages = pages
        self.depth = (pages + 128 * 8) * 12 * 16
        self.ew = (engines - 1).bit_length()
        self.aw = (self.depth - 1).bit_length()
        self.row_mask = (1 << self.aw) - 1

        self.wr = False
        self.pending = False
        self.dest = 0
        self.owner = 0
        self.payload = 0
        self.keys = 0
        self.values = 0
        self.ram: dict[int, list[int]] = {}

    def reset(self) -> None:
        """Synchronous reset only clears the pending output valid flag."""
        self.pending = False

    def row_of(self, kv_byte_offset: int) -> int:
        """Extract the SRAM row index from a 38-bit byte offset."""
        return ((kv_byte_offset & _ADDR_MASK) >> 10) & self.row_mask

    @property
    def valid(self) -> tuple[int, ...]:
        """Return per-engine 8-bit valid masks for the current pending output."""
        if not self.pending:
            return (0,) * self.engines
        return tuple(0xFF if i == self.owner else 0 for i in range(self.engines))

    def _parse_ready(self, ready: Sequence[int] | int) -> list[int]:
        if isinstance(ready, int):
            return [(ready >> (8 * i)) & 0xFF for i in range(self.engines)]
        if len(ready) == 0:
            return [0] * self.engines
        if len(ready) != self.engines:
            raise ValueError(f"expected {self.engines} ready bytes, got {len(ready)}")
        return [r & 0xFF for r in ready]

    def step(
        self,
        rst_n: int | bool = 1,
        lookup_valid: int | bool = 0,
        store: int | bool = 0,
        engine: int = 0,
        kv_out: int = 0,
        lookup_hit: int | bool = 0,
        kv_byte_offset: int = 0,
        ready: Sequence[int] | int = (),
    ) -> Outputs:
        """Sample pre-edge combinational/registered outputs, then advance on posedge clk."""
        rst_n = bool(rst_n)
        lookup_valid = bool(lookup_valid)
        store = bool(store)
        engine &= (1 << self.ew) - 1
        if engine >= self.engines:
            raise ValueError(f"engine index {engine} out of range for {self.engines} engines")
        kv_out &= _KV_MASK
        lookup_hit = bool(lookup_hit)
        row = self.row_of(kv_byte_offset)
        ready_bytes = self._parse_ready(ready)

        consume = self.pending and (ready_bytes[self.owner] == 0xFF)
        read = lookup_hit and not self.wr
        lookup_stall = int(read and self.pending and not consume)
        outputs = Outputs(lookup_stall, self.valid, self.keys, self.values)

        # Head SRAM banks update using the pre-edge wr/payload pipeline registers.
        if lookup_hit and self.wr:
            self.ram[row] = [
                (((self.payload >> (4096 + b * 512)) & _HEAD_MASK) << 512)
                | ((self.payload >> (b * 512)) & _HEAD_MASK)
                for b in range(8)
            ]
        elif read and not lookup_stall:
            entry = self.ram.get(row)
            if entry is None:
                self.keys = 0
                self.values = 0
            else:
                keys_acc = 0
                values_acc = 0
                for b in range(8):
                    word = entry[b]
                    keys_acc |= (word & _HEAD_MASK) << (b * 512)
                    values_acc |= ((word >> 512) & _HEAD_MASK) << (b * 512)
                self.keys = keys_acc
                self.values = values_acc

        if not rst_n:
            self.reset()
        else:
            if consume:
                self.pending = False
            if not lookup_stall:
                old_dest = self.dest
                if lookup_valid:
                    self.wr = store
                    self.dest = engine
                    if store:
                        self.payload = kv_out
                if read:
                    self.pending = True
                    self.owner = old_dest

        return outputs
