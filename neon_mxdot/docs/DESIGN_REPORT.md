# neon_mxdot Design & Signoff Report (M0–M5 + M7 Preview)

**Design:** `tt_um_neon_mxdot` (`ROWS = 4`, MXFP4 × INT8 decode GEMV engine for `gpt-oss-20b` expert weights, with LFSR + IEEE 802.3 CRC-32 Built-In Self-Test)  
**PDK / Stdcell Library:** `sky130A` / `sky130_fd_sc_hd` (130 nm CMOS, 5 metal layers)  
**Toolchain:** Open-source only — Verilator 5.055, Icarus Verilog, cocotb, SymbiYosys + Yices, Yosys + ABC (`dsec`), LibreLane 3.0.17 (OpenROAD, OpenSTA, Magic, KLayout, Netgen)  
**Date:** 2026-12-02

![tt_um_neon_mxdot SKY130 GDS layout](tt_um_neon_mxdot_layout.png)

---

## 1. Executive Summary & Signoff Table

| Check | Tool / Flow | Target / Criterion | Result | Status |
|---|---|---|---|---|
| Golden model vs float64 `gemv_q_ref` (V1) | `pytest model` (K = 2880, nb = 90) | SPEC §2.4 rounding bound | 23/23 passed (worst 1.2% of bound) | **PASS** |
| RTL Lint | `verilator --lint-only -Wall` | 0 errors, 0 warnings | 0 errors, 0 warnings | **PASS** |
| RTL Simulation (V2a–V2c, V3, BIST) | cocotb + Verilator (`R = 4, 3, 1`) | Bit-exact vs `mxdot_model.py` | 6/6 test suites passed | **PASS** |
| Formal Verification (V4) | SymbiYosys (`lane`, `core_prove4`, `core_bmc3`, `core_bmc4`) | Induction / BMC depth 60 | All 4 formal tasks passed | **PASS** |
| RTL vs Synthesized Netlist Equivalence | Yosys + ABC `dsec -F 6` | Sequential equivalence | `Networks are equivalent` (20.9s) | **PASS** |
| Synthesized Gate-Level Sim (V6-syn) | Icarus + `sky130_fd_sc_hd` models | Bit-exact incl. `t6_bist` | Passed | **PASS** |
| Post-PnR Routed Gate-Level Sim (V6-routed) | Icarus on `tt_um_neon_mxdot.nl.v` | Bit-exact incl. `t6_bist` | Passed (30.1s) | **PASS** |
| Detailed Routing DRC | OpenROAD TritonRoute | 0 errors | **0 errors** (58,248 vias) | **PASS** |
| Antenna Check | OpenROAD | 0 violating nets / pins | **0 nets / 0 pins** | **PASS** |
| Magic Full DRC | Magic (`drc(full)`) | 0 errors, 0 illegal overlaps | **0 errors / 0 overlaps** | **PASS** |
| KLayout DRC & GDS XOR | KLayout | 0 DRC errors, Magic == KLayout | **0 errors** | **PASS** |
| Layout vs Schematic (LVS) | Netgen | 0 unmatched devices/nets/pins | **0 errors** | **PASS** |
| Power Grid / IR Drop (TT 1.80 V) | OpenROAD PDN + IR drop | < 5% drop | **1.16 mV worst** (0.064%) | **PASS** |
| Multi-Corner Hold STA (all 9 corners) | OpenSTA + RCX SPEF | ≥ 0 ns slack | **0 violations** (`+0.148 ns` worst) | **PASS** |
| Typical / Fast Setup STA (6 TT & FF corners) | OpenSTA + RCX SPEF @ 50 MHz | ≥ 0 ns slack | **0 violations** (`+5.93 ns` TT / `+8.16 ns` FF) | **PASS** |
| Worst-Case Slow Setup STA (`max_ss_100C_1v60`) | OpenSTA + RCX SPEF @ 50 MHz | 20 ns target | `-0.469 ns` (5 paths → **48.85 MHz** SS Fmax) | **NOTE** |

> **Timing note (`max_ss_100C_1v60`):** The chip achieves **102.6 MHz reg-to-reg Fmax** (71.1 MHz with 8 ns IO delay) at typical `nom_tt_025C_1v80`, **167 MHz** reg-to-reg at `nom_ff_n40C_1v95`, and **48.85 MHz** at worst-case `max_ss_100C_1v60` (100 °C, 1.60 V, max RC parasitics). The 5 critical paths at SS (−469 ps at 50 MHz) all traverse the 44-bit adder carry chain inside `mxdot_fma`'s `ADD` stage synthesized with `SYNTH_STRATEGY = "AREA 0"`. Operating at 48 MHz (or synthesizing with `DELAY` / splitting the 44-bit adder with a carry-select stage) closes all 9 corners with positive slack.

---

## 2. Physical Implementation & Area Breakdown

### 2.1 Die & Footprint (`asic/neon_mxdot/config.json`, run `m5_4x2`)

| Metric | Value |
|---|---|
| Tiny Tapeout Footprint | **4×2 tile** (`677.12 × 225.76 µm`) |
| Die Area | `152,867 µm²` (`0.153 mm²`) |
| Core Area (75 standard-cell rows) | `135,880 µm²` |
| Standard-Cell Area (pre-fill) | `91,829.3 µm²` (**67.58%** utilization) |
| Standard Cells (excluding fill) | `12,542` instances |
| Fill / Decap Cells | `13,634` instances (`44,051 µm²`) |
| Clock Tree Buffers / Inverters | `145` buffers + `14` inverters (`2,196 µm²`) |
| Timing / Hold Repair Buffers | `1,669` instances (`14,604 µm²`) |
| Antenna Diodes | `3,347` instances (`8,376 µm²`) |
| Signal Vias | `58,248` |

> **Floorplan lesson learned:** An initial 3×2 tile (`505.08 × 225.76 µm`, `100,784 µm²` core) reached **84.5% post-CTS utilization** because the 256-bit rotating activation shift register (`mxdot_dotpath`) requires hold-repair buffers on direct flop-to-flop links, causing global routing congestion (`GRT-0116`, `met1`/`met2` at ~76% usage). Moving to the official 4×2 Tiny Tapeout footprint (`677.12 × 225.76 µm`) brought post-CTS utilization down to 67.6% and routed cleanly with 0 DRC and 0 antenna violations.

### 2.2 Pre-PnR Area by Module (`sky130_fd_sc_hd`, `tt_025C_1v80`)

| Module | Cells | Area (µm²) | Share | Sequential Share | Role |
|---|---:|---:|---:|---:|---|
| `mxdot_fma` | 2,881 | 28,313.4 | 55.0% | 48.2% | 14-stage radix-4 single-rounding FP32 FMA |
| `mxdot_dotpath` (excl. lanes) | 424 | 9,326.4 | 18.1% | 87.9% | 32-byte rotating INT8 activation buffer + 17b dot acc |
| `mxdot_lane` (×2) | 224 | 1,411.4 | 2.7% | 0.0% | Multiplier-less E2M1 × INT8 shift-add lanes |
| `mxdot_core` (excl. sub) | 884 | 8,516.9 | 16.5% | 58.8% | Byte-stream FSM, `dx`, `acc[0..3]`, READ serializer |
| `mxdot_bist` | 378 | 3,589.7 | 7.0% | 45.3% | 16-bit LFSR stimulus + IEEE 802.3 CRC-32 BIST |
| `tt_um_neon_mxdot` glue | 34 | 352.8 | 0.7% | 21.3% | Reset synchronizer, pin muxes, `bist_start` edge detect |
| **Total (flat)** | **4,827** | **51,518.2** | **100%** | **55.4%** | **992 flip-flops total** |

---

## 3. Multi-Corner Post-PnR Static Timing Analysis (20 ns / 50 MHz Clock, 8 ns IO Delay)

| Corner | Hold WNS (ns) | Hold Vio | Setup WNS (ns) | Setup Reg-to-Reg (ns) | Setup Vio | Max Cap Vio |
|---|---:|---:|---:|---:|---:|---:|
| `nom_tt_025C_1v80` | `+0.390` | 0 | `+5.953` | `+10.319` | 0 | 0 |
| `min_tt_025C_1v80` | `+0.385` | 0 | `+5.976` | `+10.387` | 0 | 0 |
| `max_tt_025C_1v80` | `+0.388` | 0 | `+5.933` | `+10.250` | 0 | 0 |
| `nom_ff_n40C_1v95` | `+0.151` | 0 | `+8.175` | `+14.079` | 0 | 0 |
| `min_ff_n40C_1v95` | `+0.152` | 0 | `+8.190` | `+14.126` | 0 | 0 |
| `max_ff_n40C_1v95` | `+0.148` | 0 | `+8.163` | `+14.030` | 0 | 0 |
| `nom_ss_100C_1v60` | `+1.026` | 0 | `-0.344` | `-0.344` | 4 | 0 |
| `min_ss_100C_1v60` | `+1.019` | 0 | `-0.217` | `-0.217` | 4 | 0 |
| `max_ss_100C_1v60` | `+1.025` | 0 | `-0.469` | `-0.469` | 5 | 0 |

---

## 4. Power & Energy Efficiency (Post-PnR OpenSTA, `nom_tt_025C_1v80` @ 50 MHz)

| Component | Power |
|---|---:|
| Internal Power | `5.392 mW` |
| Switching Power | `3.580 mW` |
| Leakage Power | `0.145 µW` (`144.7 nW`) |
| **Total Power** | **`8.972 mW`** |

At 50 MHz and `R = 4` (1.22 weights/cycle = 61.0 M weights/s, IO-bound by Tiny Tapeout's 8 input pins), this shuttle macro consumes **~147 pJ/weight** on 130 nm CMOS — dominated by the serialized 8-bit interface and clock/control overhead rather than the shift-add datapath itself (`mxdot_lane` is only 2.7% of total logic area). The scaled-up wide datapath (Section 6 / M7) amortizes that control and FMA overhead across 512 parallel weights/cycle.

---

## 5. Built-In Self-Test (M5 BIST)

`mxdot_bist` implements both command-triggered (`OP_BIST = 0x10`, returning `0x01`/`0x00`) and pin-triggered (`uio_in[6]` rising edge when idle, driving `uio_out[5]` = `bist_pass`) self-test:
- Drives `OP_CLEAR`, 4 pseudo-random `OP_BLOCK` frames generated from a 16-bit maximal-length Galois LFSR (`0xB400`, seed `0xACE1`), and `OP_READ` through the full `mxdot_core` datapath (422 bytes, ~450 cycles = 9 µs at 50 MHz).
- Hits all 16 E2M1 codes on both low and high lanes, plus `acc_zero`, `add`, `sub`, and `up`/`down` rounding paths.
- Folds the `4 × ROWS` READ bytes through IEEE 802.3 CRC-32 (`0xEDB88320`) and checks against the golden signature (`0xC9DA5A58` at `ROWS = 4`).
- Verified bit-exact in Verilator RTL, Yosys + ABC `dsec` equivalence, synthesized GLS, and post-PnR routed GLS.

---

## 6. Path to Full `gpt-oss-20b` ASIC (M7 & Real 20B Verification)

1. **Bit-Exact `gpt-oss-20b` GPU Emulation (`emu/gpt_oss_asic_emu.py`, `emu/dispatch_colab_gpu.sh`):**
   - Uses an exponent-lift + PTX `fma.rn.f32` Triton CUDA kernel (`_neon_mxdot_gemv_kernel`) proven **0-bit-mismatch** against `mxdot_model.py` across 50,000 adversarial FMA corners and `N = 32, K = 2880` (`nb = 90`, both checkpoint and split-nibble layouts) on a headless Colab Tesla T4 GPU via `/opt/colab/bin/colab`.
   - **Real `openai/gpt-oss-20b` Layer 0 Expert 0 end-to-end MLP verification** (`post_attention_layernorm` + `gate_up_proj` `5760 × 2880` + `down_proj` `2880 × 2880`, real HuggingFace MXFP4 safetensors):
     - `gate_up_proj` (`neon_mxdot` ASIC contract) vs INT8-activation FP64 `gemv_q_ref`: `max_rel = 3.45e-7`, `rel_rmse = 1.69e-7`, **`cos_sim = 1.0000000`**
     - `gate_up_proj` vs unquantized FP32 reference: `max_rel = 6.95e-3`, `rel_rmse = 6.93e-3`, **`cos_sim = 0.9999760`**
     - Full Expert 0 MLP (8-bit LUT + 2-Newton RMSNorm → `neon_mxdot` `gate_up_proj` → 64-segment PWL Clamped SwiGLU → `neon_mxdot` `down_proj`) vs exact FP32: `max_rel = 3.23e-3`, `rel_rmse = 7.69e-3`, **`cos_sim = 0.9999730`**
   - Exported an 8-row real `openai/gpt-oss-20b` Layer 0 slice (`neon_mxdot/tb/gpt_oss_20b_real_vectors.npz`) verified bit-for-bit on the **post-PnR routed SKY130 gate-level netlist** (`t7_real_gptoss_20b_vectors`).
2. **M7 High-Bandwidth Scale-Up Array (`rtl/mxdot_wide_array.sv`, `P = 32, R = 16` = 512 MACs/cycle):**
   - Verified lint-clean (`verilator -Wall`) and bit-exact across 200 back-to-back 512-weight cycles (102,400 weights, including ±49,152 extremes) in `tb/test_wide_array.py`.
   - Synthesized to `sky130_fd_sc_hd` (`tt_025C_1v80`, 5 ns ABC target): **`619,659 µm²` (`0.620 mm²`)**, `87,057` standard cells (`9.44%` sequential = `58,481 µm²`), or **`1,210 µm²` per multiplier-less MXFP4×INT8 lane including pipelined 32-to-1 exact adder tree**.
   - At 500 MHz (or scaled process node), one `0.62 mm²` (130 nm) array streams **256 G weights/s (~136 GB/s)**, matching an RTX 3050's measured 140 GB/s decode bandwidth; four arrays match **544 GB/s** (>140 tok/s on `gpt-oss-20b`).
3. **MoE Router Top-4 of 32 (`rtl/moe/router_top4.sv`):**
   - Streaming 1-logit/cycle IEEE 754 FP32 selector using order-preserving bit transform (zero FP subtractors, deterministic index tie-breaking).
   - Verified lint-clean, **formally proven by k-induction** (`formal/router_top4.sby`), cocotb-verified across 206 directed & random 32-expert tokens, and synthesized to **`13,937 µm²`** (`1,478` cells, 50.3% sequential) on `sky130_fd_sc_hd`.
