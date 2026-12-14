"""cocotb verification of rtl/mem/weight_dma.sv + rtl/mem/sdram_ctrl.sv
against model/weight_dma.py and model/sdram.py.
"""
from __future__ import annotations

import os
import random
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.sdram import SdramChip, decode_addr
from model.weight_dma import DmaDescriptor, stream_weights

CLK_NS = 10
ADDR_SPACE = 1 << 25


class DmaHarness:
    def __init__(self, dut):
        self.dut = dut
        self.chip = SdramChip()
        self.mem_words: dict[int, int] = {}
        self.cycles = 0

    def write_backing_word(self, byte_addr: int, word: int) -> None:
        word_addr = byte_addr & ~0x3
        word &= 0xFFFFFFFF
        self.mem_words[word_addr] = word
        w = word_addr >> 2
        col_w = w & 0xFF
        bank = (w >> 8) & 0x3
        row = (w >> 10) & 0x1FFF
        self.chip.mem[(bank, row, (col_w << 1) | 0)] = word & 0xFFFF
        self.chip.mem[(bank, row, (col_w << 1) | 1)] = (word >> 16) & 0xFFFF

    def read_backing_word(self, byte_addr: int) -> int:
        return self.mem_words.get(byte_addr & ~0x3, 0)

    async def step(self):
        await FallingEdge(self.dut.clk)
        self.cycles += 1
        d = self.dut
        cmd = int(d.sd_cmd.value)
        ba = int(d.sd_ba.value)
        a = int(d.sd_a.value)
        dqm = int(d.sd_dqm.value)
        dq_in = int(d.sd_dq_out.value) if int(d.sd_dq_oe.value) else 0
        dq = self.chip.step(cmd, ba=ba, a=a, dqm=dqm, dq_in=dq_in)
        d.sd_dq_in.value = dq if dq is not None else 0

    async def reset(self):
        d = self.dut
        d.rst_n.value = 0
        d.desc_valid.value = 0
        d.desc_base_addr.value = 0
        d.desc_num_words.value = 0
        d.desc_stride.value = 0
        d.out_ready.value = 0
        d.sd_dq_in.value = 0
        for _ in range(4):
            await self.step()
        d.rst_n.value = 1
        await RisingEdge(d.clk)

    async def run_descriptor(
        self,
        desc: DmaDescriptor,
        rng: random.Random | None = None,
        ready_prob: float = 1.0,
    ) -> None:
        d = self.dut
        expected = stream_weights(self.read_backing_word, desc)

        # Wait until desc_ready
        while True:
            await self.step()
            if int(d.desc_ready.value):
                break

        d.desc_valid.value = 1
        d.desc_base_addr.value = desc.base_addr
        d.desc_num_words.value = desc.num_words
        d.desc_stride.value = desc.stride
        await RisingEdge(d.clk)
        d.desc_valid.value = 0

        got: list[tuple[int, bool]] = []
        saw_done = False

        for _ in range(max(200, desc.num_words * 40)):
            await self.step()

            if int(d.done.value):
                saw_done = True
                break

            ready = int(rng.random() < ready_prob) if rng is not None else 1
            d.out_ready.value = ready

            if int(d.out_valid.value) and ready:
                got.append((int(d.out_data.value), bool(int(d.out_last.value))))

        assert saw_done, f"DMA did not assert done for {desc}"
        assert got == expected, (
            f"Mismatch for {desc}:\n  got={got[:8]}\n  exp={expected[:8]}"
        )


@cocotb.test()
async def test_weight_dma_directed(dut):
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    h = DmaHarness(dut)
    await h.reset()

    # Populate 64 sequential words starting at 0x1000
    for i in range(64):
        h.write_backing_word(0x1000 + i * 4, 0xA5000000 | i)

    # 1. Zero-word descriptor
    await h.run_descriptor(DmaDescriptor(base_addr=0x1000, num_words=0, stride=4))

    # 2. Single-word descriptor
    await h.run_descriptor(DmaDescriptor(base_addr=0x1000, num_words=1, stride=4))

    # 3. Sequential burst of 16 words
    await h.run_descriptor(DmaDescriptor(base_addr=0x1000, num_words=16, stride=4))

    # 4. Strided burst (stride=8 bytes, 8 words)
    await h.run_descriptor(DmaDescriptor(base_addr=0x1000, num_words=8, stride=8))


@cocotb.test()
async def test_weight_dma_random_backpressure(dut):
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    h = DmaHarness(dut)
    await h.reset()

    rng = random.Random(42)

    for trial in range(10):
        num_words = rng.randint(1, 24)
        stride = rng.choice([4, 8, 12, 16])
        base_addr = rng.randint(0, (1 << 14) - 1) & ~0x3

        for i in range(num_words):
            addr = (base_addr + i * stride) & (ADDR_SPACE - 1)
            h.write_backing_word(addr, rng.getrandbits(32))

        ready_prob = rng.uniform(0.25, 0.95)
        await h.run_descriptor(
            DmaDescriptor(base_addr=base_addr, num_words=num_words, stride=stride),
            rng=rng,
            ready_prob=ready_prob,
        )


def test_weight_dma_sim(tmp_path):
    from tb.grid_sim import run_sim

    netlist = os.getenv("WEIGHT_DMA_NETLIST")
    sim = os.getenv("SIM", "verilator")
    dma_sources = [os.path.join(ROOT, "rtl/mem/weight_dma.sv")]
    if netlist:
        models = os.environ["SKY130_MODELS"]
        dma_sources = [os.path.join(models, "primitives.v"),
                       os.path.join(models, "sky130_fd_sc_hd.v"), netlist]
    run_sim(
        tmp_path, "tb.test_weight_dma", "weight_dma_top", sim=sim,
        sources=dma_sources + [
            os.path.join(ROOT, "rtl/mem/sdram_ctrl.sv"),
            os.path.join(ROOT, "tb/weight_dma_top.sv"),
        ],
        defines={"WEIGHT_DMA_GLS": 1} if netlist else {},
        build_args=["-Wno-PINMISSING", "-Wno-TIMESCALEMOD", "-Wno-SPECIFYIGN"]
        if netlist and sim == "verilator" else [],
        always=True,
    )
