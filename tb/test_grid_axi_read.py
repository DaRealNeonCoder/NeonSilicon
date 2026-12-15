"""Cocotb + pytest testbench for grid_axi_read."""

import hashlib
import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer

from model.grid_axi_read import ADDR_MASK, FRAGMENT_BITS, GridAxiReadModel, local_araddr
from tb.grid_sim import run_sim

PORTS = 4
DATA_W = 512
BEATS = 2048 // DATA_W
DATA_BYTES = DATA_W // 8
DATA_MASK = (1 << DATA_W) - 1
PORT_MASK = (1 << PORTS) - 1


def beat_payload(tag: int, port: int, beat: int) -> int:
    """Return deterministic 512-bit beat data keyed by (tag, port, beat)."""
    key = f"{tag:#x}:{port}:{beat}".encode("ascii")
    return int.from_bytes(hashlib.shake_128(key).digest(DATA_BYTES), "little") & DATA_MASK


def pack_ports(values: list[int], width: int) -> int:
    mask = (1 << width) - 1
    out = 0
    for p, val in enumerate(values):
        out |= (val & mask) << (p * width)
    return out


def expected_rsp_data(tag: int) -> int:
    frags = []
    for p in range(PORTS):
        frag = 0
        for b in range(BEATS):
            frag |= beat_payload(tag, p, b) << (b * DATA_W)
        frags.append(frag)
    return pack_ports(frags, FRAGMENT_BITS)


async def step_cycle(
    dut,
    model: GridAxiReadModel,
    *,
    rst_n: int = 1,
    req_valid: int = 0,
    req_addr: int = 0,
    arready: int = 0,
    rvalid: int = 0,
    rlast: int = 0,
    rresp: int = 0,
    rdata: int = 0,
    check: bool = True,
):
    """Drive inputs, check combinational outputs against model, and clock posedge."""
    dut.clk.value = 0
    dut.rst_n.value = rst_n
    dut.req_valid.value = req_valid
    dut.req_addr.value = req_addr & ADDR_MASK
    dut.arready.value = arready & PORT_MASK
    dut.rvalid.value = rvalid & PORT_MASK
    dut.rlast.value = rlast & PORT_MASK
    dut.rresp.value = rresp
    dut.rdata.value = rdata
    await Timer(5, unit="ns")

    exp = model.step(
        rst_n=rst_n,
        req_valid=req_valid,
        req_addr=req_addr,
        arready=arready,
        rvalid=rvalid,
        rlast=rlast,
        rresp=rresp,
        rdata=rdata,
    )

    if check:
        assert int(dut.req_ready.value) == exp.req_ready
        assert int(dut.rsp_valid.value) == exp.rsp_valid
        assert int(dut.arvalid.value) == exp.arvalid
        assert int(dut.araddr.value) == exp.araddr
        assert int(dut.arlen.value) == exp.arlen
        assert int(dut.arsize.value) == exp.arsize
        assert int(dut.arburst.value) == exp.arburst
        assert int(dut.rready.value) == exp.rready
        assert int(dut.fault.value) == exp.fault
        if exp.rsp_valid:
            assert int(dut.rsp_data.value) == exp.rsp_data

    dut.clk.value = 1
    await Timer(5, unit="ns")
    return exp


async def reset_dut(dut, model: GridAxiReadModel, cycles: int = 2) -> None:
    for idx in range(cycles):
        await step_cycle(dut, model, rst_n=0, check=(idx > 0))


async def issue_staggered_ar(
    dut,
    model: GridAxiReadModel,
    req_addr: int,
    arready_seq: list[int],
) -> None:
    """Issue one request across staggered arready cycles and verify AR fields."""
    exp_araddr = local_araddr(req_addr, PORTS)
    for idx, arready in enumerate(arready_seq):
        out = await step_cycle(
            dut,
            model,
            req_valid=1,
            req_addr=req_addr,
            arready=arready,
        )
        assert out.araddr == exp_araddr
        assert out.arlen == BEATS - 1
        assert out.arsize == 6
        assert out.arburst == 1
        if idx < len(arready_seq) - 1:
            assert out.req_ready == 0
        else:
            assert out.req_ready == 1
            return
    raise AssertionError("arready_seq did not complete AR handshake")


async def drive_ooo_r_burst(
    dut,
    model: GridAxiReadModel,
    rng: random.Random,
    tag: int,
    *,
    initial_rvalid: int = 0,
) -> None:
    """Deliver BEATS per port in out-of-order interleaved arrival across ports."""
    beat_idx = [0] * PORTS
    # Different base probabilities per port force different completion times.
    port_probs = [0.55, 0.35, 0.85, 0.45]
    rng.shuffle(port_probs)
    bogus_tested = False

    if initial_rvalid:
        # Caller already injected beat 0 on ports marked in initial_rvalid on previous rsp_valid cycle.
        for p in range(PORTS):
            if (initial_rvalid >> p) & 1:
                beat_idx[p] = 1

    for _ in range(200):
        pre = model.eval()
        if pre.rsp_valid:
            assert pre.rready == PORT_MASK
            return

        rvalid = 0
        rlast = 0
        rresp = 0
        rdata_ports = [0] * PORTS
        for p in range(PORTS):
            if beat_idx[p] < BEATS:
                if rng.random() < port_probs[p]:
                    b = beat_idx[p]
                    rvalid |= 1 << p
                    rdata_ports[p] = beat_payload(tag, p, b)
                    if b == BEATS - 1:
                        rlast |= 1 << p
            elif not bogus_tested and (pre.rready & (1 << p)) == 0:
                # Port is already full while rsp_valid==0; slave asserting rvalid with bad
                # rresp/rlast must be ignored because rready[p] == 0.
                bogus_tested = True
                rvalid |= 1 << p
                rdata_ports[p] = DATA_MASK
                rlast |= 1 << p
                rresp |= 0b11 << (2 * p)

        out = await step_cycle(
            dut,
            model,
            rvalid=rvalid,
            rlast=rlast,
            rresp=rresp,
            rdata=pack_ports(rdata_ports, DATA_W),
        )
        for p in range(PORTS):
            if ((rvalid >> p) & 1) and ((out.rready >> p) & 1):
                beat_idx[p] += 1

    raise AssertionError("Timed out waiting for out-of-order R burst")


@cocotb.test()
async def test_staggered_arready_ooo_r_and_reassembly(dut):
    rng = random.Random(101)
    model = GridAxiReadModel(ports=PORTS, data_w=DATA_W)
    await reset_dut(dut, model)

    # Verify staggered arready + out-of-order R reassembly across multiple stripe addresses.
    cases = [
        (0x00_0000_0000, [0b0001, 0b0000, 0b0110, 0b1000], 0x1001),
        (0x00_0000_4096 + 513, [0b1010, 0b0100, 0b0001], 0x2002),
        (0x3F_FFFF_F123, [0b0010, 0b1001, 0b0100], 0x3003),
    ]

    for req_addr, arready_seq, tag in cases:
        await issue_staggered_ar(dut, model, req_addr, arready_seq)
        await drive_ooo_r_burst(dut, model, rng, tag)
        rsp = await step_cycle(dut, model)
        assert rsp.rsp_valid == 1
        assert rsp.fault == 0
        assert rsp.rsp_data == expected_rsp_data(tag)

    # Back-to-back response test: on rsp_valid==1, drive beat 0 of next burst on all ports.
    b2b_tag_0 = 0x4004
    b2b_tag_1 = 0x5005
    await issue_staggered_ar(dut, model, 0x00_0001_0000, [0b1111])
    await drive_ooo_r_burst(dut, model, rng, b2b_tag_0)

    # Cycle where rsp_valid==1 for b2b_tag_0: rready must be all-1s; immediately accept beat 0 of b2b_tag_1.
    rdata_b1_0 = pack_ports([beat_payload(b2b_tag_1, p, 0) for p in range(PORTS)], DATA_W)
    rsp0 = await step_cycle(dut, model, rvalid=PORT_MASK, rlast=0, rresp=0, rdata=rdata_b1_0)
    assert rsp0.rsp_valid == 1
    assert rsp0.rready == PORT_MASK
    assert rsp0.rsp_data == expected_rsp_data(b2b_tag_0)

    await drive_ooo_r_burst(dut, model, rng, b2b_tag_1, initial_rvalid=PORT_MASK)
    rsp1 = await step_cycle(dut, model)
    assert rsp1.rsp_valid == 1
    assert rsp1.fault == 0
    assert rsp1.rsp_data == expected_rsp_data(b2b_tag_1)


@cocotb.test()
async def test_sticky_fault_injection(dut):
    model = GridAxiReadModel(ports=PORTS, data_w=DATA_W)
    await reset_dut(dut, model)

    # 1) Inject rresp != 0 on port 2 beat 1 -> fault must latch and remain sticky.
    await issue_staggered_ar(dut, model, 0x8000, [0b1111])
    for b in range(BEATS):
        rresp = (0b10 << (2 * 2)) if b == 1 else 0
        rlast = PORT_MASK if b == BEATS - 1 else 0
        rdata = pack_ports([beat_payload(0x6001, p, b) for p in range(PORTS)], DATA_W)
        out = await step_cycle(dut, model, rvalid=PORT_MASK, rlast=rlast, rresp=rresp, rdata=rdata)
        assert out.fault == (1 if b >= 2 else 0)

    rsp = await step_cycle(dut, model)
    assert rsp.rsp_valid == 1
    assert rsp.fault == 1

    # Subsequent clean transfer keeps fault=1 until rst_n=0.
    await issue_staggered_ar(dut, model, 0x9000, [0b1111])
    for b in range(BEATS):
        rlast = PORT_MASK if b == BEATS - 1 else 0
        rdata = pack_ports([beat_payload(0x6002, p, b) for p in range(PORTS)], DATA_W)
        out = await step_cycle(dut, model, rvalid=PORT_MASK, rlast=rlast, rresp=0, rdata=rdata)
        assert out.fault == 1
    assert (await step_cycle(dut, model)).fault == 1

    await reset_dut(dut, model)
    assert (await step_cycle(dut, model)).fault == 0

    # 2) Premature rlast=1 on port 1 beat 0 -> fault must latch and remain sticky.
    await issue_staggered_ar(dut, model, 0xA000, [0b1111])
    for b in range(BEATS):
        if b == 0:
            rlast = 0b0010  # premature on port 1
        elif b == BEATS - 1:
            rlast = PORT_MASK
        else:
            rlast = 0
        rdata = pack_ports([beat_payload(0x6003, p, b) for p in range(PORTS)], DATA_W)
        out = await step_cycle(dut, model, rvalid=PORT_MASK, rlast=rlast, rresp=0, rdata=rdata)
        assert out.fault == (1 if b >= 1 else 0)
    assert (await step_cycle(dut, model)).fault == 1

    await reset_dut(dut, model)
    assert (await step_cycle(dut, model)).fault == 0

    # 3) Missing rlast=0 on port 3 final beat -> fault must latch and remain sticky.
    await issue_staggered_ar(dut, model, 0xB000, [0b1111])
    for b in range(BEATS):
        rlast = 0b0111 if b == BEATS - 1 else 0  # missing on port 3
        rdata = pack_ports([beat_payload(0x6004, p, b) for p in range(PORTS)], DATA_W)
        out = await step_cycle(dut, model, rvalid=PORT_MASK, rlast=rlast, rresp=0, rdata=rdata)
        assert out.fault == 0
    rsp = await step_cycle(dut, model)
    assert rsp.rsp_valid == 1
    assert rsp.fault == 1

    # Reset clears fault, followed by clean bit-exact transfer.
    await reset_dut(dut, model)
    await issue_staggered_ar(dut, model, 0xC000, [0b1111])
    for b in range(BEATS):
        rlast = PORT_MASK if b == BEATS - 1 else 0
        rdata = pack_ports([beat_payload(0x6005, p, b) for p in range(PORTS)], DATA_W)
        await step_cycle(dut, model, rvalid=PORT_MASK, rlast=rlast, rresp=0, rdata=rdata)
    clean = await step_cycle(dut, model)
    assert clean.rsp_valid == 1
    assert clean.fault == 0
    assert clean.rsp_data == expected_rsp_data(0x6005)


@cocotb.test()
async def test_mid_flight_reset_recovery(dut):
    rng = random.Random(202)
    model = GridAxiReadModel(ports=PORTS, data_w=DATA_W)
    await reset_dut(dut, model)

    # Partial AR acceptance (ports 0 and 2 sent, ports 1 and 3 pending).
    out_ar = await step_cycle(dut, model, req_valid=1, req_addr=0x0A_0000_1234, arready=0b0101)
    assert out_ar.arvalid == 0b1111
    assert out_ar.req_ready == 0

    out_ar2 = await step_cycle(dut, model, req_valid=1, req_addr=0x0A_0000_1234, arready=0b0000)
    assert out_ar2.arvalid == 0b1010
    assert out_ar2.req_ready == 0

    # Partial R fills (port 0 finishes all 4 beats -> full[0]=1; port 1 gets 2 beats;
    # port 3 gets 1 beat with rresp error -> fault=1).
    for b in range(BEATS):
        rvalid = 0b0001
        if b < 2:
            rvalid |= 0b0010
        if b == 0:
            rvalid |= 0b1000
        rlast = 0b0001 if b == BEATS - 1 else 0
        rresp = (0b11 << (2 * 3)) if b == 0 else 0
        rdata = pack_ports([beat_payload(0xDEAD, p, b) for p in range(PORTS)], DATA_W)
        await step_cycle(dut, model, rvalid=rvalid, rlast=rlast, rresp=rresp, rdata=rdata)

    mid = model.eval(req_valid=1, req_addr=0x0A_0000_1234, arready=0)
    assert mid.fault == 1
    assert mid.rsp_valid == 0
    assert mid.rready == 0b1110  # port 0 full
    assert mid.arvalid == 0b1010  # ports 0 and 2 still marked sent

    # Assert synchronous reset mid-flight.
    await reset_dut(dut, model, cycles=2)

    idle = await step_cycle(dut, model, req_valid=1, req_addr=0x1B_CDEF_0000, arready=0)
    assert idle.arvalid == PORT_MASK
    assert idle.req_ready == 0
    assert idle.rsp_valid == 0
    assert idle.rready == PORT_MASK
    assert idle.fault == 0

    # Complete a clean transfer after reset and verify bit-exact reassembly.
    clean_tag = 0x7007
    await issue_staggered_ar(dut, model, 0x1B_CDEF_0000, [0b0100, 0b0011, 0b1000])
    await drive_ooo_r_burst(dut, model, rng, clean_tag)
    done = await step_cycle(dut, model)
    assert done.rsp_valid == 1
    assert done.fault == 0
    assert done.rsp_data == expected_rsp_data(clean_tag)


def test_grid_axi_read(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sim = os.getenv("SIM", "verilator")
    build_args = (
        ["-Wall", "-Wno-TIMESCALEMOD", "-Wno-SYNCASYNCNET", "-Wno-PINCONNECTEMPTY"]
        if sim == "verilator"
        else []
    )
    run_sim(
        tmp_path,
        "tb.test_grid_axi_read",
        "grid_axi_read",
        sim=sim,
        sources=[root / "rtl/mem/grid_axi_read.sv"],
        parameters={"PORTS": PORTS, "DATA_W": DATA_W},
        timescale=("1ns", "1ps"),
        build_args=build_args,
    )
