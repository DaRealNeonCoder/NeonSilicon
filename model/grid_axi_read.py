"""Bit-exact cycle-accurate Python golden model for grid_axi_read."""

from typing import NamedTuple

ADDR_WIDTH = 38
ADDR_MASK = (1 << ADDR_WIDTH) - 1
FRAGMENT_BITS = 2048
FRAGMENT_MASK = (1 << FRAGMENT_BITS) - 1


def local_araddr(req_addr: int, ports: int = 17) -> int:
    """Strip the 4-stack and per-port stripe index to yield the 256B-aligned local ARADDR."""
    if ports < 1:
        raise ValueError(f"ports must be >= 1, got {ports}")
    stripe = 4 * ports * 256
    return (((req_addr & ADDR_MASK) // stripe) << 8) & ADDR_MASK


class AxiReadOutputs(NamedTuple):
    req_ready: int
    rsp_valid: int
    rsp_data: int
    arvalid: int
    araddr: int
    arlen: int
    arsize: int
    arburst: int
    rready: int
    fault: int


class GridAxiReadModel:
    """Cycle-accurate golden model matching rtl/mem/grid_axi_read.sv."""

    def __init__(self, ports: int = 17, data_w: int = 512):
        if ports < 1:
            raise ValueError(f"ports must be >= 1, got {ports}")
        if data_w < 8 or FRAGMENT_BITS % data_w != 0:
            raise ValueError(f"data_w must divide {FRAGMENT_BITS} and be >= 8, got {data_w}")
        beats = FRAGMENT_BITS // data_w
        if beats & (beats - 1) != 0:
            raise ValueError(f"BEATS must be a power of 2, got {beats}")
        byte_lanes = data_w // 8
        if byte_lanes & (byte_lanes - 1) != 0:
            raise ValueError(f"DATA_W/8 must be a power of 2, got {byte_lanes}")

        self.ports = ports
        self.data_w = data_w
        self.beats = beats
        self.stripe = 4 * ports * 256
        self.arlen = beats - 1
        self.arsize = byte_lanes.bit_length() - 1
        self.arburst = 0b01
        self.port_mask = (1 << ports) - 1
        self.data_mask = (1 << data_w) - 1

        self.sent = 0
        self.full = 0
        self.ptr = [0] * ports
        self.fragment = [0] * ports
        self.fault = 0

    def reset(self) -> None:
        """Clear synchronous control state (sent, full, ptr, fault)."""
        self.sent = 0
        self.full = 0
        self.ptr = [0] * self.ports
        self.fault = 0

    @property
    def rsp_data(self) -> int:
        """Pack per-port 2048-bit fragments into the PORTS*2048-bit rsp_data bus."""
        word = 0
        for p in range(self.ports):
            word |= (self.fragment[p] & FRAGMENT_MASK) << (p * FRAGMENT_BITS)
        return word

    def eval(self, req_valid: int | bool = 0, req_addr: int = 0, arready: int = 0) -> AxiReadOutputs:
        """Evaluate combinational outputs from current state and pre-posedge inputs."""
        req_v = 1 if req_valid else 0
        arready_m = arready & self.port_mask
        arvalid = (self.port_mask & ~self.sent) if req_v else 0
        req_ready = int(((self.sent | arready_m) & self.port_mask) == self.port_mask)
        rsp_valid = int(self.full == self.port_mask)
        rready = ((~self.full) & self.port_mask) | (self.port_mask if rsp_valid else 0)
        return AxiReadOutputs(
            req_ready=req_ready,
            rsp_valid=rsp_valid,
            rsp_data=self.rsp_data,
            arvalid=arvalid,
            araddr=local_araddr(req_addr, self.ports),
            arlen=self.arlen,
            arsize=self.arsize,
            arburst=self.arburst,
            rready=rready,
            fault=int(self.fault),
        )

    def step(
        self,
        *,
        rst_n: int | bool = 1,
        req_valid: int | bool = 0,
        req_addr: int = 0,
        arready: int = 0,
        rvalid: int = 0,
        rlast: int = 0,
        rresp: int = 0,
        rdata: int = 0,
    ) -> AxiReadOutputs:
        """Evaluate pre-posedge outputs and advance state across one rising clock edge."""
        out = self.eval(req_valid=req_valid, req_addr=req_addr, arready=arready)
        if not rst_n:
            self.reset()
            return out

        arready_m = arready & self.port_mask
        if out.req_ready:
            self.sent = 0
        else:
            self.sent = (self.sent | (out.arvalid & arready_m)) & self.port_mask

        for p in range(self.ports):
            if out.rsp_valid:
                self.full &= ~(1 << p)
            fire = ((rvalid >> p) & 1) and ((out.rready >> p) & 1)
            if fire:
                p_rresp = (rresp >> (2 * p)) & 0b11
                p_rlast = (rlast >> p) & 1
                is_last_beat = int(self.ptr[p] == self.beats - 1)
                if p_rresp != 0 or p_rlast != is_last_beat:
                    self.fault = 1
                beat_data = (rdata >> (p * self.data_w)) & self.data_mask
                shift = self.ptr[p] * self.data_w
                self.fragment[p] = (
                    (self.fragment[p] & ~(self.data_mask << shift)) | (beat_data << shift)
                )
                if is_last_beat:
                    self.full |= 1 << p
                self.ptr[p] = (self.ptr[p] + 1) % self.beats

        return out
