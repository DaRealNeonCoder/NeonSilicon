# NeonSilicon 5 nm ASIC Architecture Roadmap: **NeonBolt** & **NeonGrid**

This document captures our **ASAP7 (7 nm FinFET)** synthesis benchmarks, **5 nm performance/power simulations** (`tools/perf_sim.py`), the RTL optimizations verified to date, and the exact remaining engineering work for two distinct `openai/gpt-oss-20b` ASIC product targets:

1. **`NeonBolt`** — **Latency-First Single-Stream / Small-Batch Decode ASIC**
   - *Goal:* Maximum single-user `tok/s` (`~387–760 tok/s` on GDDR7, `~2,000 tok/s` on 1-chip 4× HBM3E, `~10,000+ tok/s` on a multi-die / wafer-scale All-SRAM pod).
2. **`NeonGrid`** — **Throughput-First 64–128× Concurrent Batched Serving ASIC**
   - *Goal:* Maximum aggregate `tok/s` and `tok/s/W` on a **single 5 nm package** (`4× HBM3E`, `144 GB` capacity), serving **64–128 simultaneous `gpt-oss-20b` streams** at **`10,000–20,000+ aggregate tok/s` (`~90–150 tok/s/W`)** — ~60–110× better power efficiency than an RTX 50-series GPU.

---

## 1. Measured ASAP7 (7 nm FinFET) Benchmarks & RTL Optimizations Completed

All optimizations below are lint-clean (`verilator --lint-only -Wall`), **bit-exact verified in Verilator + cocotb** (`4/4` suites passing: `tb/test_vec_add_fp32.py`, `tb/test_gpt_oss_vec_simd.py`, `tb/test_weight_dma_burst.py`, `neon_mxdot/tb/test_wide_array.py`), and synthesized on **ASAP7 7 nm FinFET (`asap7sc7p5t_RVT_TT`)** via `tools/bench_asap7.sh`:

| Block | Optimization | ASAP7 Area (µm²) | ASAP7 Delay (ps, un-tuned `map`) | Impact |
|---|---|---:|---:|---|
| `vec_add_fp32` (`PIPE_STAGES=1`, old) | Baseline 1-cycle comb FP32 adder | `150.35` | `3,467.78` | Former global Fmax bottleneck |
| `vec_add_fp32` (`PIPE_STAGES=2`, new) | 2-stage elastic FP32 pipeline | `165.16` | **`2,176.21`** | **1.59× faster critical path** (+14.8 µm²) |
| `rmsnorm_scale_pipe` (new) | 4-stage pipelined FP32 scaler | `841.21` | `1,467.12` | **5× faster/lane** (1 elem/cyc vs. 5 cyc/elem in `rmsnorm_lut`) |
| `swiglu_pwl64` | 6-stage PWL64 Clamped SwiGLU | `679.37` | `1,487.87` | 1 elem/cyc/lane |
| `mxdot_wide_row` (32 lanes) | Balanced 4- & 8-input adder trees | `740.43` | **`711.29`** | **`1.41 GHz`** even before delay-driven mapping (`mxdot_wide_array` = `8,461 µm²` / `0.00846 mm²` = **73.2× shrink vs. SKY130**) |
| `weight_dma_burst` (256b, 16-out) | Credit-tracked multi-outstanding burst DMA | `2,695.08` | `3,107.26` | Eliminates DRAM `tCAS` bubbles (>95% steady-state bus rate) |
| `gpt_oss_vec_simd` (`LANES=16`) | 1× `rmsnorm_lut` + 16× `rmsnorm_scale_pipe`, `swiglu_pwl64`, `rope_yarn`, `vec_add_fp32(P=2)` | `~60,000` (`0.06 mm²`) | — | **80× faster RMSNorm**, **16× faster SwiGLU/RoPE/VecAdd** |

### Simulated 5 nm Performance (`tools/perf_sim.py`, 5 nm @ 1.5 GHz, All-MXFP4)

| Configuration | Batch | Aggregate `tok/s` | Per-User `tok/s` | Est. Power | `tok/s/W` | Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| **NeonBolt — LPDDR5X-8533 (128b Edge)** | 1 | `59.9` | `59.9` | 8.2 W | `7.3` | Memory BW |
| **NeonBolt — GDDR7 (256b, 5070 Ti bus)** | 1 | `387.3` | `387.3` | 35.3 W | `11.0` | Memory BW |
| **NeonBolt — GDDR7 (512b, 5090 bus)** | 1 | `760.6` | `760.6` | 65.3 W | `11.6` | Memory BW |
| **NeonBolt — 1× HBM3E stack** | 1 | `533.2` | `533.2` | 30.3 W | `17.6` | Memory BW |
| **NeonBolt — 4× HBM3E stacks** | 1 | `1,983.5` | `1,983.5` | 110.6 W | `17.9` | Memory BW |
| **NeonBolt — All-SRAM Multi-Die / Wafer** | 1 | `9,931.3` | `9,931.3` | 252.0 W | `39.4` | Memory BW |
| **NeonGrid — 4× HBM3E (64 arrays, 64L SIMD)** | 64 | **`10,180.3`** | `159.1` | 112.6 W | **`90.4`** | GEMV Compute |
| **NeonGrid — 4× HBM3E (64 arrays, 64L SIMD)** | 128 | **`10,180.3`** | `79.5` | 112.6 W | **`90.4`** | GEMV Compute *(doubling to 128 arrays → ~18–20k tok/s)* |

*Note on modeling assumptions:* Model byte counts (`1.92 GB` All-MXFP4, `3.70 GB` Hybrid, FP8/BF16 KV cache), RTL cycle counts, SKY130 post-PnR metrics, and ASAP7 synthesis areas/delays are exact/measured. Peak memory bandwidths come from JEDEC/NVIDIA datasheets; effective utilization (`85–88%` ASIC streaming vs. `70%` GPU MoE decode), 5 nm frequency scaling (`1.5 GHz`), and HBM/GDDR board/PHY power are engineering estimates.

---

### NeonBolt on-chip SRAM optimization

Run `python tools/perf_sim.py --neonbolt-sram` to compare the original SRAM row above with the streaming designs. All three use batch 1, 512 tokens of context, all-MXFP4 weights, BF16 KV, 96 arrays at 1.5 GHz and 36 TB/s effective SRAM bandwidth. These are roofline estimates. Only the vector cluster has been simulated here at RTL level.

| Vector cluster | tok/s | Gain | µs/token | Exposed vector µs | Estimated array + vector logic mm² |
|---|---:|---:|---:|---:|---:|
| 16 lanes, serialized | 9,931.3 | — | 100.691 | 47.057 | 0.5352 |
| 16 lanes, streaming | 10,812.4 | +8.87% | 92.487 | 38.852 | 0.5352 |
| 64 lanes, streaming | 12,513.1 | +26.00% | 79.917 | 26.282 | 0.6432 |

[`neonbolt_sram_vec`](../rtl/top/neonbolt_sram_vec.sv) starts SwiGLU while gate/up GEMV is still producing later channels. For each expert, lay out matching gate and up rows in four tiles of 768, 704, 704 and 704 pairs. Each array handles 16 rows and each row takes 90 MXFP4 blocks. The first tile uses 96 arrays and the others use 88. At 24,000 bytes/cycle and 17 bytes/block, the modeled tile completion cycles are 98, 188, 278 and 368.

On each tile handshake the controller starts reading completed pairs in channel order. Its last activation write finishes at cycle 419 (16 lanes) or 386 (64 lanes), including one SRAM read cycle and six SwiGLU stages. The simulator subtracts the 367.2 gate/up cycles already in the memory budget before charging this work to each of the 96 expert calls. The 64-lane design also widens normalization, RoPE and residual addition. Attention stays at the baseline modeled rate, so the gain falls to 10.54% at 4,096 tokens.

Integration requires separately banked gate/up accumulators supporting reads during accumulation, plus a dedicated activation write port. At 64 lanes these ports read 512 bytes and write 256 bytes per active cycle in total. Area estimates exclude these memories, routing and controller overhead. The testbench supplies completed accumulator values and models synchronous reads. Full-chip timing, sustained bandwidth, the attention engine and die-to-die communication remain unverified. Run `python3 -m pytest -q model/test_neonbolt_sram.py tb/test_gpt_oss_vec_simd.py` with Verilator and cocotb to check the model and RTL.

## 2. Readiness Audit & Remaining Work — **NeonBolt** (Fast Single-Stream ASIC)

### What is Ready Today
- Every leaf arithmetic/control block verified bit-exact (Verilator + cocotb + SymbiYosys formal) and hardened to DRC/LVS-clean SKY130 GDS (`e2m1_mul`, `neon_mxdot`, `swiglu_pwl64`, `rmsnorm_lut`, `rope_yarn`, `online_softmax_sink`, `router_top4`, `kv_cache_ring`, `vec_add_fp32`, `sdram_ctrl`, `weight_dma`, `layer_sequencer`, `gpt_oss_top`).
- Full 24-layer `openai/gpt-oss-20b` hardware-contract emulation verified on A100-40GB (`96/96` 100% MoE Top-4 overlap, `0.9999944` logit cosine similarity, `95/96` Top-1).
- High-throughput building blocks (`gpt_oss_vec_simd`, `rmsnorm_scale_pipe`, 2-stage `vec_add_fp32`, balanced `mxdot_wide_row`, 256-bit `weight_dma_burst`) implemented, verified bit-exact, and benchmarked on ASAP7 7 nm.

### What Remains Before `NeonBolt` Tapeout
1. **Top-Level Integration (`rtl/top/gpt_oss_bolt_top.sv`):**
   - Wire `layer_sequencer` + `gpt_oss_vec_simd` (or `neonbolt_sram_vec` for the streaming SRAM variant) + `N × mxdot_wide_array` + parallel `mxdot_fma` FP32 block accumulators + `weight_dma_burst` into one unified top-level accelerator (replacing the legacy 1-lane `gpt_oss_top` + 32-bit `sdram_ctrl` path in `gpt_oss_soc.sv`).
   - Add **pipelined stage overlap** in `layer_sequencer` so `weight_dma_burst` double-buffers the next projection/expert weights while the current GEMV/vector stage finishes.
2. **Hardware Dynamic INT8 Activation Quantizer (`rtl/mx/act_quant_int8.sv`):**
   - Implement the on-chip 32-element block quantizer (`absmax = max(|x[0..31]|)`, `dx = absmax / 127`, `xq[i] = round(x[i] / dx)`) bridging FP32 `RMSNorm`/`SwiGLU` outputs directly into `mxdot_wide_array` without host intervention.
3. **Dedicated GQA Attention Datapath (`rtl/attn/gqa_attn_engine.sv`):**
   - Build the `Q · Kᵀ` dot-product + `P · V` weighted-accumulation MAC pipeline connecting `rope_yarn` → `kv_cache_ring` → `online_softmax_sink`, vectorized across the 8 query heads sharing each KV head (`64 Q / 8 KV = 8×` KV reuse).
4. **On-Chip Activation / Residual SRAM Scratchpads:**
   - Add banked on-chip SRAM macros (~`2–4 MB` via OpenRAM for open-source PnR, or commercial 5 nm SRAM compiler) to hold hidden states (`2880 × FP32`), `Q/K/V` vectors, and intermediate SwiGLU buffers (`5760 × FP32`) on-chip so zero intermediate activations ever spill to DRAM.
5. **Memory Subsystem & Host I/O IP:**
   - *1-Chip HBM3E / GDDR7 / LPDDR5X Variant:* Integrate commercial AXI5 memory controller + PHY IP and PCIe Gen5/Gen6 host interface (replacing `sdram_ctrl`).
   - *All-SRAM Multi-Die / Wafer Variant (`~10,000+ tok/s`):* Because `13.8 GB` of 5 nm SRAM requires `~2,300–2,800 mm²` (`3–4×` the `~858 mm²` reticle limit), partition weights across a multi-die **UCIe die-to-die mesh** (or wafer-scale interconnect) with deterministic ring/all-reduce collectives for tensor-parallel GEMV reduction.
6. **Physical Implementation & Signoff (ASAP7 → Commercial 5 nm):**
   - Run full OpenROAD PnR (floorplan, SRAM placement, CTS, routing, RCX SPEF) on **ASAP7** as an open-source FinFET dress rehearsal, then port to commercial 5 nm PDK with multi-corner STA, IR-drop/EM analysis, DFT scan chains + MBIST, and VCD/SAIF switching-activity power signoff.

---

## 3. NeonGrid (64–128 concurrent streams)

The [all-SRAM configuration](NEONGRID_SRAM.md) adds an optional 256-tile fabric and wider write paths. It includes separate comparisons for changing memory and scaling compute, with a sensitivity analysis for clock and manufacturing cost.

The [NeonGrid implementation and verification guide](NEONGRID.md) covers the [64/128-tile RTL fabric](../rtl/top/neongrid_fabric.sv), its INT8 KV path, weight multicast, host command queues and digital read adapters. Run `make neongrid` for elaboration, lint and tests. Physical HBM and PCIe integration and chip signoff remain open. The table in section 1 uses the earlier idealized array model at 2,048 context for NeonGrid and 512 for NeonBolt. The [current schedule](../tools/grid_perf.py) projects 24,784 aggregate tok/s at batch 128 and 2,048 context with 128 tiles and eight attention engines per cluster, assuming 1.5 GHz. That clock remains unverified.

`NeonGrid` builds on **all 6 items above from `NeonBolt`**, plus **5 batch-specific architectural blocks** to turn memory-bound single-stream GEMV into high-utilization batched GEMM on **1 single 5 nm chip + 4× HBM3E (`144 GB`)**:

1. **Weight-Stationary Multi-Activation `mxdot` GEMM Tile (`rtl/mx/mxdot_gemm_tile.sv`):**
   - Upgrade `mxdot_wide_array` (`1` activation × `R=16` weight rows) to a **2D systolic / weight-stationary tile** (`T=8..16` concurrent token activations × `R=16` weight rows) that decodes each MXFP4 E2M1 weight nibble **once** and broadcasts it across `T` shift-add lanes.
   - Scale to **64–128 tiles** (`~0.33–0.66 mm²` in 5 nm) to eliminate the GEMV compute ceiling observed at `B=64..128` (`10,180 → ~18,000–20,000 aggregate tok/s`).
2. **On-Chip MoE Token-to-Expert Radix Bucket Dispatcher (`rtl/moe/moe_batch_dispatcher.sv`):**
   - After `router_top4` selects 4 experts per token across `B=64..128` streams (`256–512` token-expert pairs), run a hardware 32-bucket counting/radix sorter in an on-chip **`4–8 MB` activation scratchpad SRAM** so all tokens routed to Expert `e` (`~8–16` tokens on average) execute as one contiguous batched GEMM, then scatter-accumulate weighted outputs back to each stream's slot.
3. **Paged FP8/INT8 KV-Cache Manager (`rtl/attn/paged_kv_ctrl.sv`):**
   - Replace single-stream `kv_cache_ring` with a **PagedAttention-style block table** indexed by `(stream_id[6:0], layer_id[4:0], page_idx)` supporting dynamic sequence lengths and continuous batching (adding/retiring streams without stalling the batch).
   - Quantize KV cache to **FP8 E4M3 / INT8** (cutting `B=128` KV capacity & read bandwidth by 2× — `3.4 GB` at 2k ctx, `13.7 GB` at 8k ctx, fitting easily in `144 GB` of 4× HBM3E) while preserving `gpt-oss-20b`'s 128-token sliding-window page reclamation on the 12 sliding layers.
4. **Batched Multi-Head GQA Attention Engine (`rtl/attn/gqa_batched_attn.sv`):**
   - At `B=128` and long context (`4k–32k`), per-stream KV reads do not share across users and become the dominant memory traffic. Pair `8` parallel KV-read channels with **`64× online_softmax_sink`** units so all 8 query heads per KV head execute concurrently while overlapping HBM KV fetches across streams.
5. **64-Lane `gpt_oss_vec_simd` + Multi-Channel Double-Buffered HBM3E DMA:**
   - Instantiate `gpt_oss_vec_simd #(.LANES(64))` (`~0.14 mm²` in 5 nm) and fan `weight_dma_burst` across all **4× HBM3E pseudo-channels** (`4.8 TB/s`) with a Layer-`L` / Layer-`L+1` ping-pong scheduler and per-stream continuous-batching command queue over PCIe Gen6.
