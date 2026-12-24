# NeonSilicon

A from-scratch hardware accelerator for the gpt-oss architecture (MXFP4 mixture-of-experts transformer), the model family trained and run by `NeonML`. Written in SystemVerilog, checked bit for bit against a golden model, and taken to FPGA timing and ASIC layout with free, open-source tools only.

The phases are in [docs/plan.md](docs/plan.md). See the [workflow roadmap](docs/WORKFLOW_ROADMAP.md) for cached simulations, CI checks and `make benchmark` comparisons.

Use the [offline Pareto report](docs/frontier.md) to compare projected throughput and cost at a fixed stream count.

[Run a resumable study](docs/studies.md) to evaluate new designs in batches and inspect the trial history offline.

Run `make regression` to [check projected throughput](docs/regressions.md) against the saved eight-design baseline before a full hardware build.

Measure cold and warm Verilator runs with [`make bench-sim-cache`](docs/sim-cache.md).

## Rules

- **$0.** Free and open-source tools only. No boards, shuttle fees or paid licenses. FPGA results come from simulation plus real place-and-route numbers; the ASIC ends as a GDS.
- **From scratch.** No HLS, no vendor IP, no SoC generators. Every block is written here.
- **Bit-exact.** Every block has a golden model written independently from the spec, and tests compare the two exactly.

## Layout

| Path | What |
|---|---|
| `rtl/` | Synthesizable SystemVerilog (`rtl/mx/`: MX number-format arithmetic, `rtl/mem/`: SDRAM controller) |
| `model/` | Golden models, written from the spec tables, plus their own tests |
| `tb/` | cocotb testbenches, run through pytest |
| `formal/` | SymbiYosys proofs |
| `synth/` | Synthesis and place-and-route wrappers (FPGA) |
| `asic/` | LibreLane configs and wrappers, one folder per hardened design |
| `tools/` | Report helpers |
| `emu/` | Bit-exact GPU (Triton/CUDA) & CPU hardware-contract emulator for `openai/gpt-oss-20b` (`gpt_oss_asic_emu.py`, 50k-corner test suite, Colab/Kaggle verification & real-weight exporter notebook) |
| `neon_mxdot/` | Self-contained chip design with its own Makefile and flow: MXFP4 x INT8 decode GEMV engine (spec, golden model, bundled `mxfp4_ref.py` MXFP4/int8 reference, RTL + BIST, cocotb, formal, synthesis, LibreLane GDS + signoff report) |
| `docs/ASIC_GUIDE.md`, `docs/ASIC_FROM_ZERO.md` | Learning guides: how industry builds an ASIC, mapped to `neon_mxdot` (the second one starts from zero) |
| `docs/SDRAM.md` | SDR SDRAM chip contract (command table, timing rules, address map) and the request spec the controller is written from |

## Setup (once)

The toolchain is the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build): Yosys, nextpnr, Verilator, Icarus, SymbiYosys and solvers, plus a Python with cocotb and pytest. In PowerShell:

```powershell
wsl -d Ubuntu-24.04 --exec bash /mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon/setup_wsl.sh
```

### ASIC flow (once)

[LibreLane](https://github.com/librelane/librelane) 3.0.17 through Nix, the way its docs recommend. It brings pinned OpenROAD, OpenSTA, Yosys, Magic, KLayout and Netgen from a binary cache (about 5 GB in `/nix`), and fetches PDKs on first use into `~/.ciel` (SKY130 is 2.2 GB). Installed with:

```bash
# as root in WSL
curl --proto '=https' --tlsv1.2 -fsSL https://artifacts.nixos.org/nix-installer | sh -s -- install --no-confirm --extra-conf "
extra-substituters = https://nix-cache.fossi-foundation.org
extra-trusted-public-keys = nix-cache.fossi-foundation.org:3+K59iFwXqKsL7BNu6Guy0v+uTlwsxYQxjspXzqLYQs=
extra-experimental-features = nix-command flakes
"
# as your user
mkdir -p ~/tools && git clone --depth 1 --branch 3.0.17 https://github.com/librelane/librelane ~/tools/librelane
```

`asic/librelane.sh <command>` runs a command inside that environment; with no arguments it opens a shell there (KLayout and Magic open windows through WSLg). `make asic` hardens `asic/e2m1_mul` to a GDS, about 3.5 minutes. The WSL VM has 3 GB of RAM plus an 8 GB swapfile (`/swapfile`); raise it with `memory=` in `%UserProfile%\.wslconfig` before the big designs.

## Run

```powershell
wsl -d Ubuntu-24.04 --exec bash -lc "cd /mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon && source env.sh && make all"
```

Or inside WSL: `source env.sh`, then `make lint`, `make test`, `make formal`, `make synth`, `make fpga`. `make test SIM=icarus` uses Icarus instead of Verilator.

## Status

### GLM-5.4 ASIC (`NeonLoop-54`)

[![NeonLoop-54 GLM-5.4 ASIC Progress](glm54/docs/progress.svg)](glm54/docs/PLAN.md)

The [Verilator cache benchmark](docs/sim-cache.md#include-aware-benchmark)
passed 157 tests per run and reused all 19 eligible builds. Wall time fell
from 581.363 s cold to 105.317 s warm (5.52× faster).

The ASAP7 A1 benchmark measured extracted TT Fmax of 719.05 MHz for
`grid_acc` (+39.6%) and 909.68 MHz for `mxdot_fma` (+36.2%). Both
passed router DRC and extracted setup, hold, and max slew at TT, SS, and FF.
[ASAP7 benchmark results](docs/WORKFLOW_ROADMAP.md#phase-a1-benchmark-status)

| Block | Simulation | Formal | SKY130 HD Area | Signoff / Notes |
|---|---|---|---|---|
| `e2m1_mul` (`rtl/mx/`) | all 4,096 inputs match golden | proven at W=8, W=16 | 3,633 µm² (72 × 83 µm die) | DRC/LVS/antenna clean, 126 MHz ECP5-85F |
| `tt_um_neon_mxdot` (`neon_mxdot/`, R=4 + BIST) | V1–V3 + `t6_bist` + `t7` real-20B + V6 syn & routed GLS pass | `lane` + `core` (`prove4`, `bmc3`, `bmc4`) pass; ABC `dsec` RTL==netlist | 94,218 µm² routed (`12,075` cells, 69.3% util on 4×2 TT tile `677 × 226 µm`) | **M0–M5 complete (9-corner 50 MHz closed)**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners** (`+0.236 ns` `max_ss_100C_1v60`, `63.7 MHz` SS r2r / `131.6 MHz` TT r2r / `208 MHz` FF r2r) ([DESIGN_REPORT.md](neon_mxdot/docs/DESIGN_REPORT.md)) |
| `swiglu_pwl64` (`rtl/act/`, 64-seg PWL Clamped SwiGLU) | 2,024 directed + random FP32 vectors bit-exact (Verilator + **routed GLS**; `rel_rmse=6.19e-5`) | k-induction proven (`formal/swiglu_pwl64.sby`) | 92,721 µm² routed (`13,431` cells, `183,331 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+1.342 ns` `max_ss_100C_1v60`, `115.9 MHz` TT r2r, `15.0 mW`) |
| `rmsnorm_lut` (`rtl/norm/`, 8b LUT + 2-NR FP32 RMSNorm) | 315 rsqrt (`max_ulp=2` over `1e-35..1e35`) + 128-d outlier vector bit-exact in Verilator and Icarus RTL and routed GLS | k-induction proven for half selection, handshake and cycle bounds (`formal/rmsnorm_lut.sby`) | 84,781 µm² stdcell (`13,583` cells, `140,255 µm²` die) | SKY130 GDS with 0 DRC, LVS, antenna and hold violations. Worst setup improved from `−2.547 ns` to `−2.071 ns` at 50 MHz. [Routing results](docs/rmsnorm-sky130.md) |
| `router_top4` (`rtl/moe/`, Top-4 of 32 FP32) | 206 directed + random 32-expert tokens bit-exact (Verilator + **routed GLS**) | k-induction proven (`formal/router_top4.sby`) | 37,799 µm² routed (`5,588` cells, `62,030 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+1.674 ns` `max_ss_100C_1v60`, `+8.768 ns` TT, `1.74 mW`) |
| `rope_yarn` (`rtl/attn/`, 7-stage FP32 RoPE + YaRN) | directed + YaRN `head_dim=64` + 1,000 random FP32 pairs bit-exact (Verilator + **routed GLS**; `rel_rmse < 5e-5`) | k-induction proven (`formal/rope_yarn.sby`) | 252,975 µm² routed (`40,085` cells, `459,879 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+2.206 ns` `max_ss_100C_1v60`, `+10.922 ns` TT r2r, `67.9 mW`) |
| `online_softmax_sink` (`rtl/attn/`, Online Softmax + Sink) | directed sink + 30 no-sink MoE Top-4 + 15×32 random attention sequences bit-exact (Verilator + **routed GLS**; `rel_rmse < 1e-4`) | k-induction proven (`formal/online_softmax_sink.sby`) | 149,376 µm² routed (`23,187` cells, `263,654 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+0.756 ns` `max_ss_100C_1v60`, `+10.284 ns` TT r2r, `32.7 mW`) |
| `kv_cache_ring` (`rtl/attn/`, 24-Layer Sliding/Full KV Cache Ring) | directed + 300-token 24-layer alternating trace bit-exact (Verilator + **routed GLS**, 2/2) | k-induction proven (`formal/kv_cache_ring.sby`, yices) | 120,880 µm² routed (`18,053` cells, `184,399 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+1.765 ns` `max_ss_100C_1v60`, `+8.853 ns` TT) |
| `sdram_ctrl` (`rtl/mem/`, 32-bit word, open-row, refresh) | 5 cocotb tests: directed, row hit/miss, 1,200-transaction random soak (720 reads / 480 writes, 26 REF) and refresh-under-load, all bit-exact vs the Python SDR SDRAM chip model with **0 protocol violations** in Verilator RTL and [routed GLS](docs/sdram-ctrl-gls.md) | k-induction proven (`formal/sdram_ctrl.sby`, boolector): no ACT to an open bank, no RD/WR to a closed or wrong row, tRCD/tRAS/tRC/tRRD respected, REF only with all banks precharged | 24,781 µm² stdcell (`3,035` cells, `41,278 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+8.947 ns` `max_ss_100C_1v60`, `+0.155 ns` `max_ff_n40C_1v95` hold) |
| `weight_dma` (`rtl/mem/`, Weight-Streaming DMA) | Directed and 10 seeded backpressure descriptors bit-exact vs `model/weight_dma.py` in Verilator RTL and [routed GLS](docs/weight-dma-gls.md) with the RTL `sdram_ctrl` and Python SDRAM model | BMC depth 25 (`formal/weight_dma.sby`, boolector) | 9,998 µm² stdcell (`1,257` cells, `17,632 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+9.065 ns` `max_ss_100C_1v60`, `+0.161 ns` `min_ff_n40C_1v95` hold) |
| `layer_sequencer` (`rtl/ctrl/`, Layer-Loop Sequencer) | 4 cocotb scenarios bit-exact vs `model/layer_sequencer.py` in Verilator RTL and [Icarus routed GLS](docs/layer-sequencer-gls.md), including 24 layers with randomized backpressure | k-induction proven (`formal/layer_sequencer.sby`, z3) | 4,193 µm² stdcell (`478` cells, `8,460 µm²` die) | **Hardened SKY130 GDS**: 0 DRC, 0 LVS, 0 antenna, **0 setup & 0 hold vio across all 9 corners @ 50 MHz** (`+11.062 ns` `max_ss_100C_1v60`, `+0.179 ns` `min_ff_n40C_1v95` hold) |
| `vec_add_fp32` (`rtl/norm/`, IEEE-754 FP32 RNE Residual Adder) | 23 directed + 1,000 seeded additions with 35% backpressure bit-exact in Verilator and Icarus RTL and two-stage routed GLS | 4 SymbiYosys jobs passed, including two-stage flow control and equivalence with an always-ready consumer | 29,159 µm² stdcell (`4,525` cells, `54,447 µm²` die) for two stages | Two-stage SKY130 GDS met 50 MHz at all nine corners with `+0.764 ns` setup and `+0.163 ns` hold worst slack. 0 Magic DRC, KLayout DRC, LVS and antenna violations. Part 2 ECO reached zero slew, cap and fanout violations across nine corners at 50 MHz, with +0.990 ns setup, +0.173 ns hold and 2/2 routed GLS. External DRC and antenna gates remain open on that candidate. [Part 2 A5 results](docs/WORKFLOW_ROADMAP_PT2.md#a5-routed-validation) |
| `gpt_oss_top` (`rtl/top/`, Top-Level Accelerator Integration) | cocotb 2-layer token pass (`tb/test_gpt_oss_top.py`) bit-exact vs `model/gpt_oss_top.py` | k-induction proven (`formal/gpt_oss_top.sby`, z3) | 657,255 µm² stdcell (`98,023` cells, `1,054,600 µm²` die) | **Hardened SKY130 GDS (Colab)**: 0 DRC, 0 LVS, 0 antenna, 0 hold vio all 9 corners, `+4.837 ns` TT setup (`65.9 MHz` TT / `39.4 MHz` SS) |
| `gpt_oss_soc` (`rtl/top/`, Full-System SoC Wrapper) | cocotb 2-layer & **24-layer `gpt-oss-20b`** token passes (`tb/test_gpt_oss_soc.py`) over `sdram_ctrl` + `model/sdram.py` + `mxdot_wide_array` (168 blocks) bit-exact vs `model/gpt_oss_soc.py` (**0 SDRAM protocol violations**) | — | — | Connects `gpt_oss_top` + `weight_dma` + `sdram_ctrl` + `mxdot_wide_array` with descriptor mapping (`QKV`, `O_PROJ`, `EXPERT`) and external SDRAM pins |
| `mxdot_wide_array` (`neon_mxdot/`, M7 `P=32, R=16`) | 200 cycles × 512 weights (102,400 weights) bit-exact | k-induction proven (`neon_mxdot/formal/mxdot_wide_array.sby`, yices) | 619,659 µm² SKY130 / **8,461 µm² ASAP7 (7 nm)** | 512 MXFP4 weights/cycle; balanced adder trees hit `711 ps` (`1.41 GHz`) on ASAP7 7 nm FinFET (`tools/bench_asap7.sh`) |
| `gpt_oss_vec_simd` + `rmsnorm_scale_pipe` (`rtl/top/`, `rtl/norm/`, `LANES=16`) | 16-lane bit-exact cocotb over full 2,880-d RMSNorm + SwiGLU + RoPE + 2-stage `vec_add_fp32` (`tb/test_gpt_oss_vec_simd.py`) | `rmsnorm_scale_pipe` k-induction proven (`formal/rmsnorm_scale_pipe.sby`, 7/7 covers); `gpt_oss_vec_simd` compositional k-induction proven (`formal/gpt_oss_vec_simd.sby`, `LANES=2`, 8/8 covers) | ~60,000 µm² ASAP7 (`0.06 mm²`) | Eliminates scalar non-GEMV bottleneck (**80× faster RMSNorm**, **1.59× faster `vec_add_fp32` Fmax**, unlocks `~2,000 tok/s` on 4× HBM3E & `~9,931 tok/s` on SRAM) |
| `grid_dma_sram_tb` (two DMA readers, one SRAM stack) | Verilator and Icarus each checked 36 shared reads, 72 full-width transfers and two mid-burst resets | ABC bounded safety through 14 frames with two credits and 8-bit payloads, 7/7 Bitwuzla covers by step 16 | No ASIC run | Integration test only. Simulation uses four credits and 34,816-bit payloads. No area or timing measurement. |
| `grid_hbm_dma` (`rtl/mem/`, 4-stack HBM ping-pong DMA + bank replay) | Verilator (4.68 s) & Icarus (4.07 s) 3/3 cocotb tests + 11 golden model tests: independent descriptors, ping-pong overlap, 3× zero-refetch bank replay, invalid `desc_blocks`, mid-burst reset | Bitwuzla BMC depth 10 (`formal/grid_hbm_dma.sby`, `ROWS=4`), 3/3 covers reached by step 8 | No SKY130 run | Yosys `synth_ecp5` (`ROWS=4`): `51,871` cells (`27,714` `LUT4`, `9,152` `TRELLIS_FF`, `4,352` `TRELLIS_DPR16X4`). Async `ram` read maps to distributed RAM rather than BRAM. |
| `grid_axi_read` (`rtl/mem/`, striped read-only AXI HBM stack adapter) | Verilator & Icarus 3/3 cocotb tests + 7 golden model tests (`PORTS=4, DATA_W=512`): staggered `arready`, OOO R-beat reassembly, sticky `fault` on `rresp`/bad `rlast`, mid-flight reset | Bitwuzla k-induction `prove` depth 12 (`formal/grid_axi_read.sby`, `PORTS=2`), 3/3 covers reached by step 6 | No SKY130 run | Proves AR fanout, stack-stripped `araddr`, 4-beat reassembly, sticky `fault`, and synchronous reset clearing `fault`/`rsp_valid`. |
| `grid_kv_sram` (`rtl/mem/`, 8-head cluster KV SRAM + lockstep GQA valid/ready) | Verilator & Icarus 3/3 cocotb tests + 6 golden model tests (`ENGINES=4, PAGES=1`): 8-head store/read, one-hot KV isolation, partial `ready` stall, zero-bubble handoff, mid-pending reset | Bitwuzla BMC depth 10 (`formal/grid_kv_sram.sby`, `ENGINES=4, DEPTH=192`), 3/3 covers reached by step 5 | No SKY130 run | Proves one-hot engine `valid` isolation, `lookup_stall` & output stability under partial `ready`, head-0 write-to-read integrity, and reset clearing `valid`/`lookup_stall`. |
| `grid_multicast` (2 and 4 readers) | Verilator and Icarus each checked 260 ordered reads per configuration plus per-lane fault recovery | Bitwuzla k-induction for atomic grants, address agreement and sticky mismatch, 10/10 covers | No SKY130 run | Yosys generic synthesis counted 95 cells for 2 readers and 284 for 4. No routed timing or GLS. |
| `weight_dma_burst` (`rtl/mem/`, 256-bit, 16 outstanding) | Verilator + Icarus bit-exact, 278 beats in 7 completed descriptors plus mid-burst reset | Bitwuzla k-induction at default widths, 4/4 covers (credits, FIFO ordering, addresses and completion checked) | No SKY130 run | 12,513 generic cells. ECP5-85K out of context 123.4 MHz at 100 MHz target, 8,673 TRELLIS_COMB and 4,224 FF. Prior ASAP7 estimate 2,695 µm² |
| `emu/` (`gpt_oss_asic_emu.py`, `run_20b_full_gen_gpu.py`) | 50k adversarial FMA corners + full 24-layer `openai/gpt-oss-20b` on Colab A100-40GB | — | — | **Full 24-layer 20B ASIC emulation**: `96/96` (100%) MoE Top-4 overlap, `0.9999944` 201k-vocab logit `cos_sim` (`0.000395 nats` KL), `32/32` identical free-running tokens on Fibonacci & SRAM/DRAM, `95/96` (99.0%) teacher-forced Top-1 |

### 5 nm ASIC Roadmap (`NeonBolt` & `NeonGrid`)
The [NeonGrid RTL guide](docs/NEONGRID.md) describes the 64/128-tile fabric, host interfaces, `make neongrid` verification target and [throughput projections](tools/grid_perf.py).

The [all-SRAM variant](docs/NEONGRID_SRAM.md) adds resident weight and KV banks, 128/256-tile configurations, paired writes and a [package cost model](tools/neon_cost.py). Run `make neongrid-sram` for its focused tests.

See [docs/ASIC_ARCHITECTURE_ROADMAP.md](docs/ASIC_ARCHITECTURE_ROADMAP.md) for the ASAP7 (7 nm FinFET) synthesis benchmarks, 5 nm `tok/s` & `tok/s/W` performance simulator (`tools/perf_sim.py`), and remaining engineering work for both **`NeonBolt`** (single-stream ultra-low-latency ASIC) and **`NeonGrid`** (64–128× concurrent batched serving ASIC).

## Phase 0 exercises (write these yourself)

1. UART transmitter and receiver, with a cocotb loopback test.
2. Synchronous FIFO, with a formal proof: no overflow or underflow, and data comes out in order.
3. Asynchronous FIFO (Gray-code pointers, two-flop synchronizers), tested with two unrelated clocks.
