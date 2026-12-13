"""Two four-credit readers sharing preloaded stack 1 of the weight SRAM."""

from typing import NamedTuple

from model.weight_dma_burst import burst_reads


class Outputs(NamedTuple):
    desc_ready: int
    req_valid: int
    grant: int
    req_addr: int
    rsp_valid: bool
    rsp_data: int
    out_valid: int
    out_data: tuple[int, int]
    out_last: int
    done: int


class GridDmaSram:
    def __init__(self, stripes: list[int]):
        if len(stripes) != 8:
            raise ValueError("expected eight preloaded stripes")
        self.stripes = tuple(stripes)
        self._start(0)

    def _start(self, count: int):
        self.beats = burst_reads(
            lambda addr: self.stripes[addr // 17408], 4352, count, 17408,
            addr_width=38, data_width=34816,
        )
        self.issued = self.returned = self.done = 0
        self.consumed = [0, 0]

    def step(self, rst_n: bool, desc_valid: bool, count: int, out_ready: int,
             load: bool = False) -> Outputs:
        """Predict pre-edge signals, then advance the transaction scoreboard.

        Descriptors require both readers ready. Loads rewrite existing contents
        and block requests without delaying an already scheduled response.
        Only valid lanes carry meaningful data. Ignore outputs during reset.
        """
        if not rst_n:
            self._start(0)
            return Outputs(0, 0, 0, 0, False, 0, 0, (0, 0), 0, 0)

        # Both readers see the same issued and returned prefixes, but may
        # consume at different rates. Outstanding credit includes the SRAM hop.
        desc_ready = req_valid = out_valid = out_last = 0
        data = [0, 0]
        for i, consumed in enumerate(self.consumed):
            lane = 1 << i
            if consumed == len(self.beats):
                desc_ready |= lane
            if self.issued < len(self.beats) and self.issued - consumed < 4:
                req_valid |= lane
            if consumed < self.returned:
                out_valid |= lane
                data[i] = self.beats[consumed].data
                if self.beats[consumed].last:
                    out_last |= lane

        grant = 3 if req_valid == 3 and not load else 0
        addr = self.beats[self.issued].addr if req_valid else 0
        response = self.issued > self.returned
        payload = self.beats[self.returned].data if response else 0
        outputs = Outputs(desc_ready, req_valid, grant, addr, response, payload,
                          out_valid, (data[0], data[1]), out_last, self.done)

        if desc_valid and desc_ready == 3:
            if not 1 <= count <= 8:
                raise ValueError("descriptor must read one to eight stripes")
            self._start(count)
        else:
            self.returned = self.issued
            if grant:
                self.issued += 1
            self.done = out_last & out_ready
            for i in range(2):
                if out_valid & out_ready & (1 << i):
                    self.consumed[i] += 1
        return outputs
