# Project `NeonLoop-54`: Speed-First Multi-Chip ASIC Plan for GLM-5.4

![NeonLoop-54 GLM-5.4 ASIC Progress](progress.svg)

One unified, cycle-deterministic, speed-first multi-chip ASIC die (`glm54/` inside `NeonSilicon`) targeting **`zai-org/GLM-5.4`** (`GlmLoopForConditionalGeneration`). Built under `NeonSilicon`'s rules (**$0 open-source toolchain, from-scratch SystemVerilog, bit-exact golden models, SymbiYosys formal proofs, Two-Tier ASAP7 + SKY130 signoff**) and organized into **9 parallel community workstreams (W0–W8, 28 claimable work packages)**.

See [`glm54/CONTRIBUTING.md`](../CONTRIBUTING.md) to claim a work package or toolstack bounty, and [`glm54/docs/SPEC.md`](SPEC.md) (generated from [`spec.json`](spec.json)) for the frozen wire-level bus and CSR contracts.

---

## 1. Locked Architectural Decisions

| # | Decision Branch | Locked Choice | Speed (`tok/s`) & Engineering Rationale |
| :---: | :--- | :--- | :--- |
| **1** | **v1 Modality Scope** | **Text / Reasoning Loop-MoE-MLA-DSA Core** *(host-injected vision embeddings; ViT in v2)* | Cuts v1 RTL surface area ~25% while delivering 100% of reasoning/coding decode speed |
| **2** | **Numeric Precision** | **Dual-Mode Hybrid MXFP4 + MXFP8 Tile** *(MoE in MXFP4; Attention/Dense/Router/MTP in MXFP8; CSR 100% MXFP8 mode)* | Cuts total weights `~785 → ~414 GB` & active reads `~58 → ~39.2 GB/tok` (~1.45× faster) with benchmark parity (`RadixArk/GLM-5.4-MXFP4-FP8`: 97.4% GSM8K, 100% AIME 2025, 98.78% HumanEval, 73.03% Terminal-Bench 2.1); reuses `rtl/mx/e2m1_mul.sv` |
| **3** | **Memory & Pod Scale** | **All-SRAM Resident Pod (`PP=39 × TP=32` = `1,248` identical dies, `~400 MB` SRAM/die, zero HBM)** | 100% cycle-deterministic (zero HBM4/DRAM refresh stalls), `~34 µs` total active weight read (`T=1`), `13` Prelude + `14` Looped Core + `12` Coda stages (2 physical layers/stage) |
| **4** | **Intra-Stage `TP=32` Fabric** | **32-Die Wafer / Interposer Tile (`8 × 4` Planar 2D-Torus D2D, 4 cardinal ports N/S/E/W + 1 inter-stage port)** | `~10–15 ns` short-reach D2D hops slash all `212` All-Reduces from `~95 µs → ~25 µs`; clean 4-port symmetric XY router for contributors |
| **5** | **Speculative Decoding (MTP)** | **Hardware-Native `T = 1..4` Verification** (`1` base + `3` MTP drafts, 2D weight-stationary tiles + 4-slot KV rollback) | Mathematical MoE peak (`~22,500–24,500 tok/s`, **~2.3×** over `T=1`, beats `T=8`'s 256-expert union blowup) + 4× faster prefill |
| **6** | **1M-Context DSA & KV** | **Full 1M-Context On-Chip SRAM (`46.2 MB/die`, Round-Robin `pos % 32` `SP=32`) + Exact Global Top-2048 D2D Merge** *(+ CSR local-Top-64 fast mode)* | Bit-exact to stock GLM-5.4 up to 1,048,576 tokens; `0.13 µs`/layer indexer scan; zero-cost Pass-2 index replay; uniform `4` SWA tokens/die |
| **7** | **Decode Control Loop** | **Autonomous On-Silicon Decode Loop** *(Hardware Sampler + MTP Verifier on Stage 38 + direct Stage 38 → Stage 0 loopback)* | Eliminates `~5–15 µs` host PCIe round-trip (+8–12% `tok/s`); streams accepted token IDs asynchronously to host |
| **8** | **Repo & Toolstack** | **`glm54/` inside `NeonSilicon` + Explicit Workstream W8 (Multi-Chip EDA & Community Toolstack)** | Reuses `rtl/{common,norm,act,attn}/` & 60+ existing `tools/` scripts; adds spec codegen, multi-die Perfetto stitcher, weight sharder & PR `tok/s` bot |
| **9** | **PR Merge & Physical Bar** | **Two-Tier Gate:** Tier 1 fast RTL/Cocotb/Formal/ASAP7-Fmax merge + Tier 2 parallel ASAP7 (`>= 1.5 GHz`) PnR & SKY130 GDS hardening | High contributor velocity without sacrificing bit-exactness, `Fmax`, or DRC/LVS/GLS signoff |

---

## 2. Exact GLM-5.4 Hardware Parameters & On-Die SRAM Budget

### Model Constants (`zai-org/GLM-5.4` + Hybrid `MXFP4-FP8`)
* **Dimensions:** `hidden_size = 6,144` (`192/die`), `vocab_size = 154,880` (`4,840/die`), `intermediate_size = 12,288` (`384/die`), `moe_intermediate_size = 2,048` (`64/die` = **2 MXFP4 blocks**).
* **Layer Stack (`78` physical → `106` effective):**
  * **Stages `0..12` (13 Tiles, 26 Prelude layers):** Layers `0..2` Dense FFN; Layers `3..25` MoE.
  * **Stages `13..26` (14 Tiles, 28 Looped Core layers):** All MoE; executed **twice** via physical **Stage 26 → Stage 13 loopback** with **Gated Progressive Updates** (`x_k = x_{k-1} + beta_k * (h_k - x_{k-1})`).
  * **Stages `27..38` (12 Tiles, 24 Coda layers + Stage 38 LM Head & Layer 78 MTP):** All MoE; Stage 38 drafts `3` MTP tokens locally (`~3 µs`) and loops `T=4` bundle straight to **Stage 0**.
* **MLA + DSA Attention:** `num_attention_heads = 64` (`2/die`), `q_lora_rank = 2,048`, `kv_lora_rank = 512`, `qk_nope_head_dim = 192`, `qk_rope_head_dim = 64`, `v_head_dim = 256`; DSA `index_n_heads = 32` (`1/die`), `index_head_dim = 128`, `index_topk = 2,048`; Pass-2 `loop_swa_window = 128` (`4` tokens/die).
* **MoE Routing:** `256` routed experts (Top-8 `sigmoid` + `e_score_correction_bias`, renorm × `2.5`) + `1` shared expert (`9` active experts/token/layer).

### Per-Die All-SRAM Memory Budget (`1` of `1,248` Identical Dies, `2` Physical Layers/Die)

| SRAM Bank Partition | Capacity / Die | Contents & Access Pattern |
| :--- | :---: | :--- |
| **Weight SRAM — MoE MXFP4** | `322 MB` | `2` layers × `257` experts × `1/32` TP shard (`5.15 GB × 2 / 32` max on MoE stages; Dense stages `0..1` use `<40 MB`) |
| **Weight SRAM — MLA/DSA/Router MXFP8** | `16 MB` | `2` layers of `W_DQ, W_UQ, W_DKV, W_UK, W_UV, W_O`, DSA Indexer, Router, Loop Gates *(Stage 38 also pins LM Head + MTP shard)* |
| **1M-Context MLA + DSA KV SRAM (`SP=32`)** | `46.2 MB` | `32,768` round-robin (`pos % 32`) tokens/die × `2` layers × `(576 B MLA latent + 128 B k_idx)` + 4-slot MTP rollback |
| **Pass-1 DSA Index Cache + Pass-2 SWA Bank** | `2.0 MB` | Caches Pass-1 surviving local KV pointers per layer for zero-cost Pass-2 replay + `4`-token/die local Pass-2 SWA ring |
| **Activation, Loop-State & Tile Scratchpad** | `13.8 MB` | `T=4` hidden states, saved Loop Pass-1 entry residual `x_0`, streaming `gate/up` accumulators, D2D collective buffers |
| **Total On-Die Deterministic SRAM** | **`400 MB`** | **`43.3 TB/s` sustained internal SRAM BW per die (512 banks × 512-bit @ 1.5 GHz, 88% eff)** |

---

## 3. System & Microarchitecture Diagrams

```mermaid
flowchart LR
    subgraph POD["NeonLoop-54 Pod: 39 Identical Wafer-Tiles (PP=39 x TP=32 = 1,248 Identical Dies, Zero HBM)"]
        direction LR
        S0["Stages 0..12\n(13 Tiles: 26 Prelude Layers)\nLayers 0-2 Dense, 3-25 MoE"]
        S13["Stages 13..26\n(14 Tiles: 28 Looped Core Layers)\nExecuted 2x + Progressive Gates"]
        S27["Stages 27..38\n(12 Tiles: 24 Coda Layers)\nStage 38: LM Head + Layer 78 MTP\n+ Hardware Sampler"]
        HOST["Host PCIe / Ethernet\n(Prompt In + Async Token Stream Out)"]

        HOST -->|"Prefill / Prompt"| S0
        S0 -->|"32-Lane Inter-Tile Link"| S13
        S13 -->|"Pass 1 -> Pass 2 Physical Loopback\n(Stage 26 -> Stage 13)"| S13
        S13 -->|"Pass 2 Exit (Stage 26 -> 27)"| S27
        S27 -->|"Autonomous T=4 MTP Return Link\n(Stage 38 -> Stage 0, Zero Host Latency)"| S0
        S27 -.->|"Async Accepted Token IDs"| HOST
    end
```

```mermaid
flowchart TB
    subgraph TILE["Inside 1 Wafer-Tile (Stage k): 8x4 Planar 2D-Torus D2D (32 Dies, ~10-15 ns/hop)"]
        direction LR
        D00["Die (0,0)"] <--> D01["Die (0,1)"] <--> D07["... Die (0,7)"]
        D30["Die (3,0)"] <--> D31["Die (3,1)"] <--> D37["... Die (3,7)"]
        D00 <--> D30
        D01 <--> D31
        D07 <--> D37
    end

    subgraph DIE["Inside 1 NeonLoop-54 Die (5nm/3nm Class Target @ 1.5 GHz, 400 MB On-Die SRAM)"]
        WSRAM["Weight SRAM Banks (~338 MB)\nMXFP4 MoE + MXFP8 MLA/DSA (32 TB/s)"]
        KVSRAM["1M-Ctx KV & DSA Index SRAM (~48 MB)\nRound-Robin SP=32 + Pass-2 SWA + 4-Slot Rollback"]
        ACT["Activation & Loop-State Scratchpad (~14 MB)"]
        MX["Dual-Mode MXFP4/MXFP8 2D Tile Array\n(64 Tiles x R=16 x T=4 MTP Lanes)"]
        ATTN["MLA + DSA Attention Unit\n(Lightning Indexer, Top-2048 Cache, FlashDecode)"]
        VEC["64-Lane Streaming Vector SIMD\n(RMSNorm, SwiGLU, RoPE, Loop Gate, MXFP8 Quant)"]
        MOE["Top-8 of 256 Sigmoid Router\n+ 4-Token Expert Union Scheduler"]
        SAMP["Stage-38 Sampler & MTP Verifier\n(Active on Stage 38; Clock-Gated on 0..37)"]
        CTRL["Stage / Loop Sequencer FSM"]
        D2D["4-Port Cardinal 2D-Torus D2D Router (N/S/E/W)\n+ Hardware All-Reduce, LSE & Top-K Merge"]
        ITL["Inter-Tile Optical/Copper Link\n(Next Stage / Loopback / Stage 38->0 Return)"]

        WSRAM --> MX
        WSRAM --> ATTN
        KVSRAM <--> ATTN
        ACT <--> MX
        ACT <--> VEC
        ACT <--> ATTN
        MX --> VEC
        VEC --> MOE
        MOE --> CTRL
        CTRL --> WSRAM
        CTRL --> MX
        CTRL --> ATTN
        MX <--> D2D
        ATTN <--> D2D
        VEC --> SAMP
        SAMP --> ITL
        ACT <--> ITL
    end
```

Run `python3 tools/glm54_perf_sim.py` to generate exact roofline projections across `T=1..8`, `L=8K..1M`, Hybrid MXFP4-FP8 vs. Pure MXFP8, and Global Top-2048 vs. Local Top-64 fast mode.

---

## 4. Parallel Community Workstreams (W0–W8, 28 Work Packages)

```mermaid
flowchart TD
    W0["W0: Spec Lock, GPU Emu, Perf Sim & Mini-Model"]
    W8["W8: Multi-Chip EDA & Community Toolstack"]
    W1["W1: Dual-Mode MXFP4/MXFP8 2D Array"]
    W2["W2: Loop Sequencer, Gates & 64L Vector SIMD"]
    W3["W3: MLA + DSA Indexer, Top-2048 & 1M Hybrid KV"]
    W4["W4: Top-8 of 256 MoE Router & Union Scheduler"]
    W5["W5: 400 MB Deterministic SRAM Hierarchy"]
    W6["W6: 4-Port 2D-Torus D2D, Collectives & Sampler"]
    W7["W7: Die Top, Multi-Tile Pod Co-Sim & Tier-2 GDS"]

    W0 --> W8
    W0 --> W1
    W0 --> W2
    W0 --> W3
    W0 --> W4
    W0 --> W5
    W0 --> W6
    W8 -.->|"Codegen, Pod Sim & PR Bot"| W1
    W8 -.-> W3
    W8 -.-> W6
    W1 --> W7
    W2 --> W7
    W3 --> W7
    W4 --> W7
    W5 --> W7
    W6 --> W7
```

### W0: Architecture Lock, Roofline Sim & Bit-Exact Reference

| ID | Status | Deliverable & Path | Reuses / Notes | Skill Track |
| :--- | :---: | :--- | :--- | :---: |
| **WP-0.1** | **Done** | **Frozen Machine-Readable Spec** (`glm54/docs/spec.json` + generated `SPEC.md`) | Single source of truth for bus structs, D2D flits, inter-tile packets & CSR map | Arch |
| **WP-0.2** | **Done** | **All-SRAM Pod Roofline Simulator** (`tools/glm54_perf_sim.py`) | Evolves `tools/perf_sim.py` for `PP=39 × TP=32`, 2D-Torus D2D, `T=4` MoE union, 1M DSA | Python |
| **WP-0.3** | Open | **Bit-Exact GPU Hardware Emulator** (`glm54/emu/glm54_asic_emu.py`) | Evolves `emu/gpt_oss_asic_emu.py` on real `zai-org/GLM-5.4` / `MXFP4-FP8` weights (Colab/GPU) | Python / Triton |
| **WP-0.4** | **Done** | [**`GLM-5.4-Mini` Golden Twin**](mini.md) (`glm54/model/glm54_mini.py`) | Functional twin (`PP=3` stages, `TP=4` [`2×2` Torus] = `12` dies, `H=192`, `E=16` Top-2, `T=4` MTP) emitting bit-exact per-die test vectors | Python |

### W1: Dual-Mode MXFP4 + MXFP8 2D Compute Engine (`glm54/rtl/mx/`)

| ID | Deliverable & Path | Reuses / Evolves From | Difficulty |
| :--- | :--- | :--- | :---: |
| **WP-1.1** | [**RTL verified**](mx.md) · `e4m3_mul.sv` — Exact OCP FP8 E4M3 × E4M3 multiplier + subnormals/NaN | Evolves `rtl/mx/e2m1_mul.sv` | Arithmetic |
| **WP-1.2** | [**RTL and synthesis**](mx.md) · `mxdot_dual_row.sv` — 32-elem Dual-Mode MXFP4/MXFP8 block dot + `UE8M0` scale + balanced tree (401.14 ps ASAP7 estimate) | Reuses `e2m1_mul.sv` + `WP-1.1` | Intermediate |
| **WP-1.3** | [**RTL and hierarchical synthesis**](mx.md) · `mxdot_dual_tile.sv` — Weight-stationary 2D tile (`R=16` rows × `T=1..4` MTP lanes, 2× MXFP4 / 1× MXFP8) | Instantiates `WP-1.2` | Advanced |
| **WP-1.4** | [**RTL and synthesis**](mx.md) · `act_quant_mxfp8.sv` and `act_quant_mxfp8_pipe.sv` — On-chip 32-elem FP32 → MXFP8 quantizer (194.12 ps pipelined ASAP7 estimate) | New | Intermediate |

### W2: Loop Transformer Control & 64-Lane Streaming Vector SIMD (`glm54/rtl/ctrl/`, `glm54/rtl/vec/`)

| ID | Deliverable & Path | Reuses / Evolves From | Difficulty |
| :--- | :--- | :--- | :---: |
| **WP-2.1** | [**RTL and synthesis**](loop_gate.md) · `loop_gate_unit.sv` — Gated Progressive Update (660.91 ps ASAP7 estimate) | Seven-stage variant of `vec_add_fp32` | Intermediate |
| **WP-2.2** | [**RTL and synthesis**](sequencer.md) · `stage_loop_sequencer.sv` — two layers per stage, loopback, MTP commit and draft (246.56 ps ASAP7 estimate) | Full and Mini stage schedules | Intermediate |
| **WP-2.3** | [**RTL and hierarchical synthesis**](simd.md) · `glm54_vec_simd.sv` — 64-lane streaming vector cluster overlapped with GEMV tiles | RMSNorm, GLM SwiGLU, RoPE, FP32 add, loop gate and MXFP8 quantization | Advanced |

### W3: MLA + DeepSeek Sparse Attention (DSA) & 1M Hybrid KV (`glm54/rtl/attn/`)

| ID | Deliverable & Path | Reuses / Evolves From | Difficulty |
| :--- | :--- | :--- | :---: |
| **WP-3.1** | [**RTL and hierarchical synthesis**](mla_rope.md) · `mla_rope_unit.sv` — Partial RoPE (`qk_rope_head_dim = 64`) + 1M-context default and YaRN profiles | Reuses the WP-2.3 rotation pipeline | Intermediate |
| **WP-3.2** | [DSA Lightning Indexer](indexer.md) — per-head FP8 dot → ReLU → weighted score stream implemented | Reuses `WP-1.2` | Intermediate |
| **WP-3.3** | `dsa_topk_cache.sv` — Local Top-K + D2D Global Top-2048 filter + CSR local-Top-64 mode + Pass-1 Index SRAM Cache | New | Advanced |
| **WP-3.4** | `hybrid_kv_sram_ctrl.sv` — Round-robin `pos % 32` 1M-ctx MLA KV + Pass-2 `4`-tok/die SWA ring + 4-slot MTP rollback | Evolves `kv_cache_ring.sv` & `grid_kv_sram.sv` | Advanced |
| **WP-3.5** | `mla_absorbed_attn.sv` — Matrix-Absorbed `Q·c_KV^T` + Online Softmax + FlashDecoding `SP=32` LSE Merge | Reuses `rtl/attn/online_softmax_sink.sv` | Advanced |

### W4: 256-Expert MoE Router & 4-Token Union Scheduler (`glm54/rtl/moe/`)

| ID | Deliverable & Path | Reuses / Evolves From | Difficulty |
| :--- | :--- | :--- | :---: |
| **WP-4.1** | `router_top8_256.sv` — Sigmoid + `e_score_correction_bias`, Top-8 of 256 streaming selector, renorm × `2.5` | Evolves `rtl/moe/router_top4.sv` | Intermediate |
| **WP-4.2** | `moe_union_sched.sv` — Deduplicates `T=1..4` tokens' Top-8 experts into 1 unique-expert union list + per-lane token bitmasks | New | **Good First Issue** |

### W5: Deterministic 400 MB On-Die SRAM Hierarchy (`glm54/rtl/mem/`)

| ID | Deliverable & Path | Reuses / Evolves From | Difficulty |
| :--- | :--- | :--- | :---: |
| **WP-5.1** | `weight_sram_bank.sv` — 512-banked `338 MB` MXFP4/MXFP8 streaming weight array (`32 TB/s` interleaved arbiter) | Evolves `rtl/mem/grid_weight_sram.sv` | Intermediate |
| **WP-5.2** | `act_loop_scratchpad.sv` — Multi-banked Activation, Loop Pass-1 `x_0` Buffer, `gate/up` Accumulator & D2D Staging SRAM | Evolves `rtl/top/neonbolt_sram_vec.sv` | Intermediate |

### W6: 4-Port `8 × 4` 2D-Torus D2D Fabric, Hardware Collectives & Stage-38 Sampler (`glm54/rtl/c2c/`)

| ID | Deliverable & Path | Reuses / Evolves From | Difficulty |
| :--- | :--- | :--- | :---: |
| **WP-6.1** | `d2d_flit_link.sv` — Short-reach UCIe-style credit-based flit link (3 VCs, light CRC) | Evolves `rtl/common/async_fifo.sv` | **Good First Issue** |
| **WP-6.2** | `torus2d_router.sv` — 4-port cardinal N/S/E/W + local `8×4` planar 2D-Torus cut-through XY router (deadlock-free dateline VC) | Instantiates `WP-6.1` | Advanced |
| **WP-6.3** | `d2d_collective_engine.sv` — Deterministic fixed-order FP32 All-Reduce overlapped with GEMV + FlashDecoding LSE + Global Top-2048 merge | Reuses `vec_add_fp32` + `WP-6.2` | Advanced |
| **WP-6.4** | `intertile_link_sampler.sv` — Inter-tile optical/copper framer + Stage-26 loopback mux + Stage-38 Hardware Sampler & MTP Verifier | New | Intermediate |

### W7: Die Top-Level, Multi-Tile Pod Co-Sim & Tier-2 Physical Signoff (`glm54/rtl/top/`, `glm54/asic/`)

| ID | Deliverable & Path | Reuses / Notes | Difficulty |
| :--- | :--- | :--- | :---: |
| **WP-7.1** | `neonloop_die_top.sv` — Full single-die top-level integrating W1–W6 with stage-role CSRs | Evolves `rtl/top/gpt_oss_top.sv` | Advanced |
| **WP-7.2** | `tb_neonloop_pod.py` — 12-die `PP=3 × TP=4` `GLM-5.4-Mini` autonomous Verilator pod co-sim (bit-exact multi-token + MTP accept/reject) | Uses `WP-8.2` | Advanced |
| **WP-7.3** | Tier-2 Physical Hardening (`glm54/asic/<block>/`) — ASAP7 routed `>= 1.5 GHz` + SKY130 DRC/LVS/antenna/9-corner GLS per macro | Reuses `tools/neon_hier_pnr.py`, `neon_signoff.py`, `asic/librelane.sh` | Physical / PnR |

### W8: Multi-Chip EDA & Community Toolstack (`tools/glm54_*`, `.github/workflows/`)

| ID | Status | Deliverable & Path | Reuses / Notes | Skill Track |
| :--- | :---: | :--- | :--- | :---: |
| **WP-8.1** | **Done** | **Spec-to-RTL/Python Codegen** (`tools/glm54_specgen.py`) | Generates `glm54_pkg.sv`, `glm54_types.py`, `SPEC.md` from `spec.json` (`--check` in CI) | Python / EDA |
| **WP-8.2** | Open | **Multi-Die Pod Co-Sim & Perfetto Stitcher** (`tools/glm54_pod_sim.py`) | Integrates with `tools/neon_perfetto.py` & `tools/bench_sim_cache.py` for multi-die bottleneck flamegraphs | Python / Verilator |
| **WP-8.3** | Open | **GLM-5.4 Hybrid Weight Sharder** (`tools/glm54_weight_pack.py`) | Packs `zai-org/GLM-5.4` / `MXFP4-FP8` safetensors into exact `PP × TP` SRAM bank images | Python / ML |
| **WP-8.4** | **Started** | **PR Speed Scorecard CI + Open Toolstack Bounties** (`.github/workflows/glm54_ci.yml` + `CONTRIBUTING.md`) | Tier-1 CI live; open `toolstack-bounty` issues welcome for any EDA/verif gap found during bring-up | DevOps / EDA |

---

## 5. Phased Timeline

```mermaid
flowchart LR
    P0["Phase 0 (Weeks 1-3)\nW0 + WP-8.1/8.4\nSpec Lock, Codegen, GPU Emu,\nPerf Sim & Mini-Model"]
    P1["Phase 1 (Weeks 3-8)\nParallel Leaf Sprint\nW1, W2.1-2.2, W3.1-3.2,\nW4, W5, W6.1, W8.2-8.3"]
    P2["Phase 2 (Weeks 7-13)\nCore Subsystems\nW2.3, W3.3-3.5,\nW6.2-6.4 + Tier-2 Leaf PnR"]
    P3["Phase 3 (Weeks 13-17)\nPod Bring-Up\nW7.1 Die Top +\nW7.2 12-Die Pod Co-Sim"]
    P4["Phase 4 (Weeks 17-22)\nSignoff & Silicon Report\nW7.3 ASAP7 1.5 GHz +\nSKY130 GDS + Final Rollup"]

    P0 --> P1 --> P2 --> P3 --> P4
```
