"""Standalone DMA request and response checks for RTL and routed netlists."""
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


@cocotb.test()
async def descriptors_and_stalls(dut):
    for name in ("rst_n", "desc_valid", "desc_base_addr", "desc_num_words",
                 "desc_stride", "req_ready", "rsp_valid", "rsp_rdata", "out_ready"):
        getattr(dut, name).value = 0
    cocotb.start_soon(Clock(dut.clk, 20, unit="ns").start())
    for _ in range(5):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    for base, count, stride in [(0, 0, 4), (32, 1, 4), (0x1fffff8, 5, 12)]:
        await FallingEdge(dut.clk)
        dut.desc_valid.value = 1
        dut.desc_base_addr.value = base
        dut.desc_num_words.value = count
        dut.desc_stride.value = stride
        await RisingEdge(dut.clk)
        assert int(dut.desc_ready.value) == 1
        await FallingEdge(dut.clk)
        dut.desc_valid.value = 0
        for index in range(count):
            addr = (base + index * stride) & 0x1ffffff
            for ready in (0, 0, 1):
                dut.req_ready.value = ready
                await RisingEdge(dut.clk)
                assert int(dut.req_valid.value) == 1
                assert int(dut.req_addr.value) == addr
                assert int(dut.req_we.value) == 0 and int(dut.req_be.value) == 15
                assert int(dut.done.value) == 0
                await FallingEdge(dut.clk)
            dut.req_ready.value = 0
            data = addr ^ 0xCAFE1234
            dut.rsp_rdata.value = data
            dut.rsp_valid.value = 1
            await RisingEdge(dut.clk)
            assert int(dut.out_valid.value) == 0
            await FallingEdge(dut.clk)
            dut.rsp_valid.value = 0
            for ready in (0, 1):
                dut.out_ready.value = ready
                await RisingEdge(dut.clk)
                assert int(dut.out_valid.value) == 1
                assert int(dut.out_data.value) == data
                assert int(dut.out_last.value) == (index == count - 1)
                assert int(dut.done.value) == 0
                await FallingEdge(dut.clk)
            dut.out_ready.value = 0
        await RisingEdge(dut.clk)
        assert int(dut.done.value) == 1 and int(dut.out_valid.value) == 0
        await RisingEdge(dut.clk)
        assert int(dut.done.value) == 0
