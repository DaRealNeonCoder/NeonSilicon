"""Cycle reference for the NeonGrid DMA request join."""


class GridMulticast:
    def __init__(self, count: int):
        if count < 1:
            raise ValueError("at least one reader is required")
        self.count = count
        self.mismatch = False

    def step(self, rst_n: bool, valid: int, addresses: list[int],
             req_ready: bool) -> tuple[int, bool, int, bool]:
        """Sample outputs before the edge, then clock the sticky error flag.

        Bit i of valid qualifies addresses[i]. Readers retain their requests
        until accepted together. Reset is synchronous and only clears the flag.
        """
        if len(addresses) != self.count or not 0 <= valid < (1 << self.count):
            raise ValueError("inputs must match the configured reader count")
        if any(not 0 <= addr < (1 << 38) for addr in addresses):
            raise ValueError("expected unsigned 38-bit addresses")

        fault = self.mismatch
        issue = False
        if valid.bit_count() == self.count:
            if len(set(addresses)) > 1:
                self.mismatch = True
            else:
                issue = not fault
        if not rst_n:
            self.mismatch = False

        accepted = valid if issue and req_ready else 0
        return accepted, issue, addresses[0], fault
