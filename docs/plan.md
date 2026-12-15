# Plan

Goal: an accelerator for gpt-oss-style models, built from scratch, with free tools only. It's done when a model trained by `NeonML` generates text on this hardware in simulation, bit-exact against the software, and the design exists as a timing-clean ASIC layout.

## Target

`NeonML`'s trained `t4` decoder: 8 layers, hidden 512, 16 experts with top-4 routing, 8 query heads and 2 KV heads, sliding window 128. About 114M parameters, about 35M used per token. At MXFP4 that is about 18 MB of weights read per generated token, so decode speed is set by memory bandwidth.

Blocks:

- **MX dot-product engine.** MXFP4 (E2M1) weights need no multipliers; each group of 32 shares one power-of-two scale (E8M0). `rtl/mx/e2m1_mul.sv` is the first brick.
- **Softmax with attention sinks.** Computed online, as in FlashAttention; the sink is a learned logit added to the denominator.
- **KV cache.** A ring buffer for the sliding-window layers.
- **RMSNorm.** Inverse square root from a lookup table plus Newton steps.
- **RoPE with YaRN scaling.** A sin/cos table in ROM.
- **SwiGLU.** Clamped at 7, with sigmoid(1.702x) done piecewise-linear.
- **Router.** Top 4 of 16 experts, via a small sorting network.

## What $0 changes

| Normally | Here |
|---|---|
| FPGA board | Verilator simulation, plus Yosys + nextpnr place-and-route on ECP5 for real fmax and resource numbers |
| SDRAM/DDR chip on a board | A memory model you write (an SDR SDRAM behavioral model with the real timing rules), driven by a controller you write |
| Tiny Tapeout or wafer.space fee | Tiny Tapeout's GitHub Actions flow and local LibreLane both produce the final GDS for free; only a real shuttle slot costs money |
| Commercial EDA | Yosys, OpenROAD, OpenSTA, Magic, KLayout, Netgen, via LibreLane |
| Paid CI | GitHub Actions is free for public repositories |

If that ever changes, buying a ULX3S or a Tiny Tapeout tile drops in without touching the design.

## Phases

### Phase 0: Toolchain and basics

- [x] OSS CAD Suite in WSL; `make all` runs lint, simulation, formal, synthesis and ECP5 place-and-route.
- [x] First brick: `e2m1_mul`, exhaustive simulation plus a formal proof.
- [x] ASIC flow: LibreLane 3.0.17 via Nix (OpenROAD, Magic, KLayout, Netgen), SKY130 PDK. `make asic` takes `e2m1_mul` to a DRC/LVS-clean GDS.
- [x] Try GF180 and IHP PDKs (`make asic PDK=gf180mcuD`), to compare area and speed across processes. *(GF180 `e2m1_mul` 80/80 stages clean: 0 DRC, 0 LVS, 0 Antenna, 255 cells, 68.8% util, `wns=-1.601 ns` at 100 MHz target / ~86.2 MHz SS `125C_4v50`.)*
- [ ] HDLBits, all of it.
- [x] UART, sync FIFO with a formal proof, async FIFO (`rtl/common/{uart_tx,uart_rx,sync_fifo,async_fifo}.sv`, `formal/sync_fifo.sby`, `tb/test_{uart,sync_fifo,async_fifo}.py`).

### Phase 1: Golden model and number formats

- Bit-exact C++ models of every block above.
- Run the t4 decoder through them in `NeonML`, behind a flag that is off by default, and compare logits with the existing `--score --dump-logits` path.
- Measure the bpb loss against fp32. That picks the formats: activations as MXFP8 or BF16, and the accumulator width.

### Phase 2: MX dot-product engine

- A 32-element block dot product: E2M1 weights times activations, an exact fixed-point sum inside the block, then the shared scale.
- Pipelined, with its sizes as parameters.
- cocotb against the C++ model: random inputs plus edge cases (the NaN scale 0xFF, zeros, overflow).
- Formal equivalence of the pipelined version against a slow, simple one.
- Track fmax and LUTs on ECP5 for every change.

### Phase 3: Chip-sized version and GDS

- Shrink the engine to Tiny Tapeout's size: 8 inputs, 8 outputs and 8 bidirectional pins, data loaded serially.
- Built-in self-test: LFSR inputs and a checksum output.
- Harden it with the free Tiny Tapeout GitHub Actions flow, and with LibreLane locally.
- Read every report: floorplan, clock tree, timing.
- Deliverable: a clean GDS, plus a gate-level simulation of the final netlist.

### Phase 4: Full accelerator in simulation

- Your own SDRAM controller and SDRAM model, plus logic to stream the weights.
  *Done: chip model (`model/sdram.py`), controller (`rtl/mem/sdram_ctrl.sv`),
  and weight-streaming DMA (`rtl/mem/weight_dma.sv`) verified by cocotb and
  formal proofs.*
- The separate 256-bit `weight_dma_burst` has a 16-entry response FIFO.
  *Verified standalone with Verilator, Icarus and SymbiYosys at default widths.
  The proof assumes initial reset and ordered responses to earlier reads.
  Reset flushes pending memory transactions. Arbitrary stalls are allowed,
  so completion has no time bound. Next, verify the memory adapter meets
  this reset contract before connecting the burst path to the SoC.*
- The NeonGrid multicast join accepts all readers together on one downstream
  transfer. For two and four readers, `make formal` proves grant conservation,
  address agreement and fault lockout after an initial reset. Producers must
  hold offers during stalls. Synchronous reset clears the fault at the edge
  and does not mask combinational grants.
- Two `weight_dma_burst` readers sharing stack 1 through `grid_multicast`
  were checked with eight SRAM stripes. The harness launches a descriptor
  only when both readers are idle. In simulation each reader has four credits
  and consumes the full 34,816-bit response independently. A load blocks new
  reads while a previously accepted response can still arrive. Hold reset
  low through a rising edge to flush synchronous SRAM response state as well
  as the asynchronously reset DMA FIFOs. Reset preserves stored weights.
  Next, check independent descriptor arrivals and bank replay through
  `grid_hbm_dma` with all four stacks. AXI return traffic needs its own
  reset contract before these conclusions can extend to HBM.
  *Done (`grid_hbm_dma`): verified all 4 stacks with independent descriptor
  arrivals, ping-pong double-buffering overlap, 3× zero-refetch bank replay,
  invalid `desc_blocks` rejection, and mid-burst reset recovery in Verilator
  and Icarus (`tb/test_grid_hbm_dma.py`, `model/grid_hbm_dma.py`), plus
  Bitwuzla BMC depth 10 and 3/3 covers (`formal/grid_hbm_dma.sby`, `ROWS=4`).
  Next, verify `grid_axi_read` and its AXI return-traffic reset contract,
  and evaluate registering `grid_hbm_dma`'s `ram` read port for BRAM/SRAM
  macro inference.*
  *Done (`grid_axi_read` & `grid_kv_sram`): `grid_axi_read` proven by
  Bitwuzla k-induction (`formal/grid_axi_read.sby`, `PORTS=2`, depth 12,
  3/3 covers) and verified bit-exact in Verilator/Icarus (`tb/test_grid_axi_read.py`,
  `model/grid_axi_read.py`) including sticky `fault` on `rresp`/bad `rlast`
  and synchronous reset clearing `sent`/`full`/`fault`. `grid_kv_sram`
  verified by Bitwuzla BMC depth 10 (`formal/grid_kv_sram.sby`, `ENGINES=4`,
  3/3 covers) and Verilator/Icarus (`tb/test_grid_kv_sram.py`,
  `model/grid_kv_sram.py`), proving one-hot engine KV isolation, partial-ready
  `lookup_stall` stability, and zero-bubble handoff.*
- An array of MX engines, plus the softmax, norm, RoPE and SwiGLU units, the router and the KV cache.
  *Done: all leaf units hardened to SKY130 GDS, plus `rtl/norm/vec_add_fp32.sv`
  and top-level integration `rtl/top/gpt_oss_top.sv` verified by cocotb.*
- A small sequencer or your own RV32I core to run the layer loop.
  *Done: `rtl/ctrl/layer_sequencer.sv` verified by cocotb (24-layer) and k-induction.*
- Train a model sized for it with `NeonML`'s trainer.
- Done when Verilator generates text with logits matching the C++ model exactly. Report the cycles per token, and tokens per second at the ECP5 fmax.

### Phase 5: Full ASIC implementation

- The two-stage FP32 residual adder met the 50 MHz setup and hold targets at
  all nine SKY130 corners and passed routed gate simulation. Slow-corner
  slew violations remain. See [the routing results](vec-add-sky130.md).
- The Phase 4 design through LibreLane on GF180 or SKY130, using the PDK's SRAM macros.
- Meet timing, pass DRC and LVS, and estimate power from a simulation dump.
- Deliverables: a layout render, area, fmax and power.

### Boss levels

- A DDR3 controller and DDR3 model.
- Your own standard cell (for example an E2M1 shift-add cell), drawn in Magic, characterized with ngspice, with a Liberty file Yosys can use.
- A tool of your own, such as a gate-level simulator or a simple placer, compared against OpenROAD.
- Scan chains inserted by hand.

## Reading

- Harris & Harris, *Digital Design and Computer Architecture*
- Sze et al., *Efficient Processing of Deep Neural Networks*
- Weste & Harris, *CMOS VLSI Design*
- The TPU v1 paper (Jouppi et al., 2017)
- The OCP Microscaling Formats (MX) v1.0 specification
- FlashAttention (Dao et al.), for online softmax
- The ZipCPU blog, for formal verification
