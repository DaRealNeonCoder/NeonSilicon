"""Unit tests for the grid_axi_read bit-exact golden model."""

from model.grid_axi_read import ADDR_MASK, FRAGMENT_BITS, GridAxiReadModel, local_araddr


def _pack_beats(beats_by_port: list[int], width: int) -> int:
    word = 0
    mask = (1 << width) - 1
    for p, val in enumerate(beats_by_port):
        word |= (val & mask) << (p * width)
    return word


def test_local_araddr():
    # Default PORTS=17: STRIPE = 4 * 17 * 256 = 17408.
    assert local_araddr(0) == 0
    assert local_araddr(17407) == 0
    assert local_araddr(17408) == 256
    assert local_araddr(17408 * 5 + 1234) == (5 << 8)
    max_addr = ADDR_MASK
    assert local_araddr(max_addr) == ((max_addr // 17408) << 8)

    # Parameterized PORTS=4: STRIPE = 4 * 4 * 256 = 4096.
    assert local_araddr(0, ports=4) == 0
    assert local_araddr(4095, ports=4) == 0
    assert local_araddr(4096, ports=4) == 256
    assert local_araddr(4096 * 13 + 777, ports=4) == (13 << 8)

    # Check AXI burst constants on the model.
    m17 = GridAxiReadModel(ports=17, data_w=512)
    out = m17.eval(req_valid=1, req_addr=17408 * 9 + 0x40, arready=0)
    assert out.araddr == (9 << 8)
    assert out.arlen == 3
    assert out.arsize == 6
    assert out.arburst == 1

    m_narrow = GridAxiReadModel(ports=4, data_w=256)
    out_n = m_narrow.eval(req_valid=1, req_addr=4096 * 2)
    assert out_n.arlen == 7
    assert out_n.arsize == 5
    assert out_n.arburst == 1


def test_staggered_arready():
    m = GridAxiReadModel(ports=4, data_w=512)

    # Cycle 0: port 0 ready only.
    o0 = m.step(req_valid=1, req_addr=0x3000, arready=0b0001)
    assert o0.arvalid == 0b1111
    assert o0.req_ready == 0
    assert m.sent == 0b0001

    # Cycle 1: ports 1 and 2 ready; port 0 already sent so arvalid[0] == 0.
    o1 = m.step(req_valid=1, req_addr=0x3000, arready=0b0110)
    assert o1.arvalid == 0b1110
    assert o1.req_ready == 0
    assert m.sent == 0b0111

    # Cycle 2: no port ready.
    o2 = m.step(req_valid=1, req_addr=0x3000, arready=0b0000)
    assert o2.arvalid == 0b1000
    assert o2.req_ready == 0
    assert m.sent == 0b0111

    # Cycle 3: port 3 ready -> req_ready asserts and sent clears on posedge.
    o3 = m.step(req_valid=1, req_addr=0x3000, arready=0b1000)
    assert o3.arvalid == 0b1000
    assert o3.req_ready == 1
    assert m.sent == 0

    # Next request sees all arvalid bits high again.
    o4 = m.eval(req_valid=1, req_addr=0x4000, arready=0)
    assert o4.arvalid == 0b1111
    assert o4.req_ready == 0
    assert o4.araddr == (0x4000 // (4 * 4 * 256)) << 8


def test_out_of_order_per_port_r_reassembly():
    m = GridAxiReadModel(ports=4, data_w=512)
    # Build distinct 512-bit beat payloads per (port, beat).
    beats = [[((p + 1) << 400) | (b << 64) | (p * 16 + b + 1) for b in range(4)] for p in range(4)]

    # Deliver beats out of order across ports:
    # Port 2 finishes early, then port 0, then port 3, then port 1.
    schedule = [
        # (rvalid_mask, beat_idx_per_port)
        (0b0100, {2: 0}),
        (0b0101, {0: 0, 2: 1}),
        (0b0100, {2: 2}),
        (0b1101, {0: 1, 2: 3, 3: 0}),  # Port 2 completes its 4th beat here.
        (0b0111, {0: 2, 1: 0, 2: 0, 3: 0}),  # Port 2 rvalid=1 while full & !rsp_valid must be ignored!
        (0b1011, {0: 3, 1: 1, 3: 1}),  # Port 0 completes.
        (0b1010, {1: 2, 3: 2}),
        (0b1000, {3: 3}),              # Port 3 completes.
        (0b0010, {1: 3}),              # Port 1 completes last.
    ]

    for step_idx, (rvalid, port_beats) in enumerate(schedule):
        pre = m.eval()
        assert pre.rsp_valid == 0
        if step_idx >= 4:
            # Port 2 is full while rsp_valid==0 -> rready[2] must be 0.
            assert (pre.rready & 0b0100) == 0

        rlast = 0
        rresp = 0
        rdata_ports = [0] * 4
        for p, b_idx in port_beats.items():
            # Inject error on ignored beat for port 2 at step 4 to verify fire gating.
            if step_idx == 4 and p == 2:
                rdata_ports[p] = (1 << 512) - 1
                rresp |= 0b11 << (2 * p)
                rlast |= 1 << p
            else:
                rdata_ports[p] = beats[p][b_idx]
                if b_idx == 3:
                    rlast |= 1 << p

        m.step(rvalid=rvalid, rlast=rlast, rresp=rresp, rdata=_pack_beats(rdata_ports, 512))
        assert m.fault == 0

    out = m.eval()
    assert out.rsp_valid == 1
    assert out.rready == 0b1111
    assert out.fault == 0

    expected_frags = [
        sum(beats[p][b] << (b * 512) for b in range(4)) for p in range(4)
    ]
    assert out.rsp_data == _pack_beats(expected_frags, FRAGMENT_BITS)


def test_back_to_back_responses():
    m = GridAxiReadModel(ports=4, data_w=512)
    burst0 = [[(0xA0 + p) << (b * 8) | (b + 1) for b in range(4)] for p in range(4)]
    burst1 = [[(0xB0 + p) << (b * 8) | (b + 9) for b in range(4)] for p in range(4)]

    # Drive all 4 beats of burst0 across all ports simultaneously.
    for b in range(4):
        rlast = 0b1111 if b == 3 else 0
        rdata = _pack_beats([burst0[p][b] for p in range(4)], 512)
        out = m.step(rvalid=0b1111, rlast=rlast, rresp=0, rdata=rdata)
        assert out.rsp_valid == 0

    # On the cycle rsp_valid==1, rready must be 0b1111; accept beat 0 of burst1 immediately.
    rdata_b1_0 = _pack_beats([burst1[p][0] for p in range(4)], 512)
    out_rsp0 = m.step(rvalid=0b1111, rlast=0, rresp=0, rdata=rdata_b1_0)
    assert out_rsp0.rsp_valid == 1
    assert out_rsp0.rready == 0b1111
    exp0 = _pack_beats([sum(burst0[p][b] << (b * 512) for b in range(4)) for p in range(4)], FRAGMENT_BITS)
    assert out_rsp0.rsp_data == exp0
    assert m.full == 0
    assert m.ptr == [1, 1, 1, 1]

    # Finish remaining 3 beats of burst1.
    for b in range(1, 4):
        rlast = 0b1111 if b == 3 else 0
        rdata = _pack_beats([burst1[p][b] for p in range(4)], 512)
        out = m.step(rvalid=0b1111, rlast=rlast, rresp=0, rdata=rdata)
        assert out.rsp_valid == 0

    out_rsp1 = m.step(rvalid=0)
    assert out_rsp1.rsp_valid == 1
    assert out_rsp1.fault == 0
    exp1 = _pack_beats([sum(burst1[p][b] << (b * 512) for b in range(4)) for p in range(4)], FRAGMENT_BITS)
    assert out_rsp1.rsp_data == exp1
    assert m.full == 0


def test_rresp_fault_sticky():
    m = GridAxiReadModel(ports=4, data_w=512)

    # Beat 0 clean, beat 1 injects SLVERR (0b10) on port 2.
    m.step(rvalid=0b1111, rlast=0, rresp=0, rdata=0)
    assert m.fault == 0
    m.step(rvalid=0b1111, rlast=0, rresp=(0b10 << (2 * 2)), rdata=0)
    assert m.fault == 1

    # Fault stays sticky across remaining beats and new clean response.
    m.step(rvalid=0b1111, rlast=0, rresp=0, rdata=0)
    m.step(rvalid=0b1111, rlast=0b1111, rresp=0, rdata=0)
    rsp = m.step(rvalid=0)
    assert rsp.rsp_valid == 1
    assert rsp.fault == 1


def test_rlast_fault_premature_and_missing():
    # Premature rlast on beat 1 (ptr == 1 != 3) on port 1.
    m = GridAxiReadModel(ports=4, data_w=512)
    m.step(rvalid=0b1111, rlast=0, rresp=0, rdata=0)
    assert m.fault == 0
    m.step(rvalid=0b1111, rlast=0b0010, rresp=0, rdata=0)
    assert m.fault == 1
    m.step(rvalid=0b1111, rlast=0, rresp=0, rdata=0)
    assert m.fault == 1

    # Missing rlast on beat 3 (ptr == 3 == BEATS - 1) on port 3.
    m.reset()
    assert m.fault == 0
    for b in range(3):
        m.step(rvalid=0b1111, rlast=0, rresp=0, rdata=0)
        assert m.fault == 0
    # Beat 3 with rlast missing on port 3 (0b0111 instead of 0b1111).
    m.step(rvalid=0b1111, rlast=0b0111, rresp=0, rdata=0)
    assert m.fault == 1
    assert m.eval().rsp_valid == 1
    assert m.eval().fault == 1


def test_reset_clears_fault_sent_full():
    m = GridAxiReadModel(ports=4, data_w=512)

    # Accumulate partial sent, partial full/ptr, and sticky fault.
    m.step(req_valid=1, req_addr=0x1000, arready=0b0101)
    assert m.sent == 0b0101
    for _ in range(4):
        m.step(rvalid=0b0001, rlast=0b0001, rresp=0, rdata=0x1234)  # premature rlast on beat 0..2
    assert m.full == 0b0001
    assert m.fault == 1

    m.step(rvalid=0b0010, rlast=0, rresp=0, rdata=0x5678)
    assert m.ptr[1] == 1

    # Synchronous reset via step(rst_n=0) clears sent, full, ptr, and fault.
    m.step(rst_n=0, req_valid=1, arready=0b1111, rvalid=0b1111, rresp=0xFF)
    assert m.sent == 0
    assert m.full == 0
    assert m.ptr == [0, 0, 0, 0]
    assert m.fault == 0

    out = m.eval(req_valid=1, req_addr=0x2000, arready=0)
    assert out.arvalid == 0b1111
    assert out.rsp_valid == 0
    assert out.rready == 0b1111
    assert out.fault == 0

    # Verify clean transfer after reset.
    beats = [[(p + 1) * 0x1111 + b for b in range(4)] for p in range(4)]
    for b in range(4):
        rlast = 0b1111 if b == 3 else 0
        m.step(rvalid=0b1111, rlast=rlast, rresp=0, rdata=_pack_beats([beats[p][b] for p in range(4)], 512))
    done = m.eval()
    assert done.rsp_valid == 1
    assert done.fault == 0
    exp = _pack_beats([sum(beats[p][b] << (b * 512) for b in range(4)) for p in range(4)], FRAGMENT_BITS)
    assert done.rsp_data == exp
