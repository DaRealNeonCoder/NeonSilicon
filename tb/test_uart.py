"""cocotb loopback and framing-error verification for rtl/common/uart_tx.sv and uart_rx.sv."""
from __future__ import annotations

import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

ROOT = Path(__file__).resolve().parents[1]
CLK_NS = 10
CLKS_PER_BIT = int(os.environ.get("UART_CLKS_PER_BIT", "16"))

LOOPBACK_WRAPPER_SV = """\
`default_nettype none

module uart_loopback_tb #(
    parameter int CLKS_PER_BIT = 16
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       tx_valid,
    output logic       tx_ready,
    input  logic [7:0] tx_data,
    output logic       tx,
    input  logic       rx_force_en,
    input  logic       rx_force_val,
    output logic       rx_valid,
    output logic [7:0] rx_data,
    output logic       frame_err
);
    logic rx_line;
    assign rx_line = rx_force_en ? rx_force_val : tx;

    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk      (clk),
        .rst_n    (rst_n),
        .tx_valid (tx_valid),
        .tx_ready (tx_ready),
        .tx_data  (tx_data),
        .tx       (tx)
    );

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk       (clk),
        .rst_n     (rst_n),
        .rx        (rx_line),
        .rx_valid  (rx_valid),
        .rx_data   (rx_data),
        .frame_err (frame_err)
    );
endmodule

`default_nettype wire
"""


async def _reset(dut) -> None:
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.rst_n.value = 0
    dut.tx_valid.value = 0
    dut.tx_data.value = 0
    dut.rx_force_en.value = 0
    dut.rx_force_val.value = 1
    for _ in range(4):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def _send_bytes(dut, payload: list[int]) -> None:
    """Drive bytes back-to-back using the tx_valid/tx_ready handshake."""
    for byte in payload:
        while int(dut.tx_ready.value) == 0:
            await FallingEdge(dut.clk)
        dut.tx_valid.value = 1
        dut.tx_data.value = byte & 0xFF
        await FallingEdge(dut.clk)
        # Wait until accepted (tx_ready drops on next cycle because tx_valid was 1)
        assert int(dut.tx_ready.value) == 0, "tx_ready must deassert after accepting byte"
        dut.tx_valid.value = 0


async def _collect_rx(dut, count: int, max_cycles: int) -> list[int]:
    """Collect `count` received bytes while verifying frame_err == 0 on every cycle."""
    received: list[int] = []
    for _ in range(max_cycles):
        await FallingEdge(dut.clk)
        assert int(dut.frame_err.value) == 0, "unexpected frame_err during loopback"
        if int(dut.rx_valid.value) == 1:
            received.append(int(dut.rx_data.value))
            if len(received) == count:
                return received
    raise AssertionError(f"Timed out waiting for {count} bytes, got {len(received)}")


@cocotb.test()
async def test_uart_loopback_back_to_back(dut):
    """Send directed corner bytes + 32 random bytes back-to-back over loopback."""
    await _reset(dut)
    assert int(dut.tx.value) == 1, "tx must idle high after reset"
    assert int(dut.tx_ready.value) == 1, "tx_ready must be high when idle"
    assert int(dut.rx_valid.value) == 0, "rx_valid must be low after reset"
    assert int(dut.frame_err.value) == 0, "frame_err must be low after reset"

    rng = random.Random(0x55AA1234)
    directed = [0x00, 0xFF, 0x55, 0xAA]
    random_bytes = [rng.randint(0, 255) for _ in range(32)]
    payload = directed + random_bytes

    max_cycles = len(payload) * 12 * CLKS_PER_BIT + 100
    rx_task = cocotb.start_soon(_collect_rx(dut, len(payload), max_cycles))
    await _send_bytes(dut, payload)
    received = await rx_task

    assert received == payload, f"Loopback mismatch: got {received!r}, want {payload!r}"

    # Verify transmitter returns cleanly to idle.
    for _ in range(2 * CLKS_PER_BIT):
        await FallingEdge(dut.clk)
        assert int(dut.frame_err.value) == 0
        assert int(dut.rx_valid.value) == 0
        if int(dut.tx_ready.value) == 1:
            break
    assert int(dut.tx_ready.value) == 1
    assert int(dut.tx.value) == 1


@cocotb.test()
async def test_uart_framing_error_and_recovery(dut):
    """Inject a stop-bit=0 framing error, a short glitch, and verify recovery."""
    await _reset(dut)

    # 1. Baseline good byte before injection.
    rx_task = cocotb.start_soon(_collect_rx(dut, 1, 20 * CLKS_PER_BIT))
    await _send_bytes(dut, [0xA5])
    assert await rx_task == [0xA5]
    for _ in range(2 * CLKS_PER_BIT):
        await FallingEdge(dut.clk)

    # 2. Inject a short 2-cycle low glitch on rx and ensure it is ignored.
    dut.rx_force_en.value = 1
    dut.rx_force_val.value = 0
    for _ in range(2):
        await FallingEdge(dut.clk)
        assert int(dut.rx_valid.value) == 0
        assert int(dut.frame_err.value) == 0
    dut.rx_force_val.value = 1
    for _ in range(2 * CLKS_PER_BIT):
        await FallingEdge(dut.clk)
        assert int(dut.rx_valid.value) == 0
        assert int(dut.frame_err.value) == 0

    # 3. Inject an 8N1 frame with stop bit = 0 (framing error).
    bad_byte = 0x3C
    bits = [0] + [(bad_byte >> i) & 1 for i in range(8)] + [0]
    frame_err_pulses = 0
    rx_valid_pulses = 0
    for bit in bits:
        dut.rx_force_val.value = bit
        for _ in range(CLKS_PER_BIT):
            await FallingEdge(dut.clk)
            frame_err_pulses += int(dut.frame_err.value)
            rx_valid_pulses += int(dut.rx_valid.value)

    # Return line to idle high and observe any remaining cycles of stop-bit check.
    dut.rx_force_val.value = 1
    for _ in range(2 * CLKS_PER_BIT):
        await FallingEdge(dut.clk)
        frame_err_pulses += int(dut.frame_err.value)
        rx_valid_pulses += int(dut.rx_valid.value)

    assert frame_err_pulses == 1, f"Expected 1 frame_err pulse, saw {frame_err_pulses}"
    assert rx_valid_pulses == 0, f"Expected rx_valid == 0 on framing error, saw {rx_valid_pulses}"

    # 4. Release override and verify normal loopback recovers cleanly.
    dut.rx_force_en.value = 0
    await FallingEdge(dut.clk)
    rx_task = cocotb.start_soon(_collect_rx(dut, 1, 20 * CLKS_PER_BIT))
    await _send_bytes(dut, [0x5A])
    assert await rx_task == [0x5A]


def test_uart_loopback(tmp_path):
    """pytest entry point: build uart_tx + uart_rx loopback wrapper and run cocotb."""
    from tb.grid_sim import run_sim

    wrapper = tmp_path / "uart_loopback_tb.sv"
    wrapper.write_text(LOOPBACK_WRAPPER_SV, encoding="utf-8")

    sim = os.environ.get("SIM", "verilator")
    sources = [
        ROOT / "rtl" / "common" / "uart_tx.sv",
        ROOT / "rtl" / "common" / "uart_rx.sv",
        wrapper,
    ]
    run_sim(
        tmp_path,
        "tb.test_uart",
        "uart_loopback_tb",
        sources,
        sim=sim,
        parameters={"CLKS_PER_BIT": CLKS_PER_BIT},
        timescale=("1ns", "1ps"),
        always=True,
        extra_env={"UART_CLKS_PER_BIT": str(CLKS_PER_BIT)},
    )
