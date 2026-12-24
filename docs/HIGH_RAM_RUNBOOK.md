# High-RAM Workstation Runbook & Backlog

A prioritized guide to the physical-design, verification, and signoff workloads in **NeonSilicon** (including **`glm54/` / `NeonLoop-54`**) that exceed 12–16 GiB VMs and should be run when a high-memory Linux/WSL machine is available.

---

## 1. Why a Higher-RAM Machine Is Needed

On our 12.67 GiB Colab VMs (with a 10.87 GiB virtual address-space cap), full-size physical-design runs for `mxdot_gemm_tile` (default 8 tokens × 16 rows, `696,990` generic cells before ABC) exhausted memory during or right before Clock Tree Synthesis (CTS):

| Design / PDK | Latest Colab Status | Local Checkpoint State |
| :--- | :--- | :--- |
| `mxdot_gemm_tile` — **GF180** (`gf180mcuD`) | Out of memory during CTS | Detailed placement verified locally |
| `mxdot_gemm_tile` — **SKY130** (`sky130A`) | Out of memory during CTS | Detailed placement verified locally |
| `mxdot_gemm_tile` — **IHP** (`ihp-sg13g2`) | Reached CTS, subsequently failed | Detailed-placement checkpoint prepared remotely (not yet downloaded) |
| `mxdot_gemm_tile` — **ASAP7** (`asap7`) | Hit memory/`repair_design` limits (`1.24M` drivers) on 12.67 GiB; repair-disabled retry reached global route before kill | Global-route restart flow ready (`tools/route_checkpoint.sh`) |

Across the 6 × 4 commercial benchmark matrix (`docs/benchmark-suite.json`), **20 / 24** design-PDK pairs are already measured — all **4 remaining unhardened pairs** are `mxdot_gemm_tile`.

---

## 2. Recommended Machine Specs & Preflight

### Hardware Targets (Engineering Estimates)

| Resource | Minimum | Preferred | Notes |
| :--- | :--- | :--- | :--- |
| **RAM** | **32 GB** | **64 GB** *(128 GB for parallel sweeps)* | OpenROAD CTS, global/detailed routing, multi-corner STA, and `repair_design` on 100k–700k cell designs are memory-bound |
| **CPU** | **8–16 cores** | **16+ cores** | Speeds up TritonRoute (`DRT_THREADS`), OpenROAD, Verilator, and parallel PDK/DSE jobs |
| **Storage** | **100 GB free** | **250 GB+ NVMe** | PDKs (`~/.ciel`), Nix store (`/nix`), OpenROAD `.odb`/`.spef`/`.gds` checkpoints, and simulation caches grow quickly |
| **GPU** | Not needed | Optional | Unnecessary for LibreLane/OpenROAD/Yosys/SymbiYosys; only used for `emu/` Triton/CUDA emulation or optional `AutoDMP`/`GEM` |

### Machine Preflight Checklist

1. **Verify RAM, swap, and disk before starting:**
   ```bash
   free -h
   df -h . ~/.ciel /nix
   ```
   > **Storage guard:** Keep at least **100 GB free** before launching large runs or checkpoint downloads. (A local drive near 1 GB free will silently halt automatic checkpoint backups.)

2. **If running under WSL2**, raise the VM RAM cap in `%UserProfile%\.wslconfig` (then `wsl --shutdown`):
   ```ini
   [wsl2]
   memory=48GB
   processors=12
   swap=16GB
   ```

3. **Do not carry over Colab's `ulimit -v` cap:** Ensure `ulimit -v` reports `unlimited` so OpenROAD/ABC/Magic can use physical RAM.

4. **Validate local PDKs and environment:**
   ```bash
   source env.sh
   python3 tools/neon_pdk.py sky130A --require magic
   python3 tools/neon_pdk.py gf180mcuD --require klayout
   python3 tools/neon_pdk.py ihp-sg13g2
   python3 tools/neon_pdk.py asap7
   ```

5. **Record peak RSS & wall time on every heavy run:** Wrap standalone commands with `/usr/bin/time -v ...` (and keep `resources.json` from `tools/neon_gemm_trial.py`) so future hardware estimates stay grounded in measured RSS.

---

## 3. Prioritized High-RAM Test & Run Queue

Work top-down. Every run should write to a **distinct run tag / fresh output directory** and never overwrite verified baselines.

### P0 — Close All 4 `mxdot_gemm_tile` Benchmark Pairs (`20/24 → 24/24`)

Goal: Obtain clean, full-flow post-route extracted measurements for `mxdot_gemm_tile` across all four PDKs, preferably **without** disabling `repair_design` or using `--fast-map` / `--light-placement` hacks.

1. **Stock LibreLane runs (`sky130A`, `gf180mcuD`, `ihp-sg13g2`):**
   ```bash
   # Run one PDK at a time on 32 GB RAM; up to 2 concurrently on 64+ GB RAM.
   for PDK in sky130A ihp-sg13g2 gf180mcuD; do
     /usr/bin/time -v asic/librelane.sh librelane \
       --pdk "$PDK" \
       --run-tag "b5_highram_${PDK}" \
       -c DRT_THREADS=8 \
       asic/mxdot_gemm_tile/config.json
   done
   ```
   * **Fallback if stock Yosys SAT `share` stalls on any PDK:** Use `tools/neon_gemm_trial.py` (keep results tagged separately from stock runs until verified):
     ```bash
     python3 tools/neon_gemm_trial.py sky130A \
       --source ~/tools/librelane --pdk-root ~/.ciel \
       --out build/highram/gemm_sky130_nosat
     ```
   * **Resuming from verified detailed-placement checkpoints** (optional fast path before clean reruns): Restore GF180 / SKY130 checkpoints (and download the remote IHP detailed-placement checkpoint once disk space is cleared) and resume at CTS with a new run tag; verify with `tools/neon_flow_log.py`.

2. **ASAP7 7 nm full routed + 3-corner (`TT`/`SS`/`FF`) extracted STA:**
   ```bash
   # Try full repair + timing ECO first on 64 GB RAM:
   THREADS=8 ASAP7_REPAIR_DESIGN=1 ASAP7_TIMING_ECO=1 \
     /usr/bin/time -v bash tools/route_grid.sh mxdot_gemm_tile
   ```
   * If `repair_design` still exceeds runtime budget, test `ASAP7_GEMM_FAST=1` first before disabling `ASAP7_REPAIR_DESIGN`, or resume from a saved global-route checkpoint:
     ```bash
     THREADS=8 bash tools/route_checkpoint.sh mxdot_gemm_tile --resume-global path/to/restart-dir
     ```

3. **Refresh and verify the 24-pair benchmark matrix & scorecard:**
   ```bash
   python3 tools/neon_bench_suite.py collect -o docs/benchmark-suite.json --evidence-root docs/evidence/b5
   python3 tools/neon_bench_suite.py verify --snapshot docs/benchmark-suite.json --evidence-root docs/evidence/b5
   python3 tools/neon_scorecard.py
   python3 tools/neon_scorecard.py --verify
   ```
   * **Pass bar:** `24 / 24` pairs measured with extracted timing, DRC/LVS/antenna counts recorded, and `neon_scorecard.py --verify` exiting `0`.

---

### P1 — Full-Chip `gpt_oss_top` (`~94k–122k` Cells) Timing Closure & Signoff

Current gaps in `docs/benchmark-suite.json` / `docs/commercial-reference-scorecard.md`:
* **SKY130 (`b5_colab_route`):** `−15.44 ns` setup, `−0.14 ns` hold, 1 antenna, `9,029` slew vio (resizer was disabled to finish on Colab).
* **IHP (`b5_ihp_top`):** `−10.59 ns` setup, `−0.19 ns` hold; stopped at IR-drop analysis (Magic DRC, LVS, and IR drop missing).
* **GF180 (`b5_gf_top`):** `−54.56 ns` setup, `−0.07 ns` hold, 1 antenna.
* **ASAP7 (`gpt_oss_top`):** `317.13 MHz`, `−2.33 ns` setup, `−0.15 ns` hold (ran with `ASAP7_TIMING_ECO=0`).
* **ICG clock-gated `gpt_oss_top`:** Measured `−26.50%` pre-route dynamic power, but full-top LEC was `INCONCLUSIVE` and no post-route VCD/PDNSim signoff exists yet.

**High-RAM tasks:**
1. **Re-run `gpt_oss_top` with post-CTS and post-GRT resizer enabled** on SKY130, IHP, and ASAP7 (`ASAP7_TIMING_ECO=1`):
   ```bash
   asic/librelane.sh librelane --pdk sky130A --run-tag highram_sky130_close -c DRT_THREADS=8 asic/gpt_oss_top/config.json
   asic/librelane.sh librelane --pdk ihp-sg13g2 --run-tag highram_ihp_signoff -c DRT_THREADS=8 asic/gpt_oss_top/config.json
   THREADS=8 ASAP7_TIMING_ECO=1 bash tools/route_grid.sh gpt_oss_top
   ```
2. **Finish IHP Magic DRC, LVS, and PDNSim IR drop** on `gpt_oss_top`.
3. **Run full-top post-route signoff checks:**
   * Formal RTL-vs-routed LEC (`make lec BLOCK=gpt_oss_top ...` and `tools/neon_lec.py` with `kepler-formal` / partitioned `EQY`).
   * SDF timing-annotated GLS (`make gls-sdf BLOCK=gpt_oss_top RUN_DIR=...`).
   * Vector-driven power & IR drop (`tools/neon_vcd_power.py --opensta` + `tools/neon_power_signoff.py`) on both baseline and ICG-gated netlists.

---

### P2 — Close A5 SKY130 Signoff (`rmsnorm_lut`, `vec_add_fp32`) & C4 ECO Turnaround

1. **Finish `vec_add_fp32` detailed replay & 9-corner post-route extraction** (zero slew/cap/fanout/DRC/antenna at 50 MHz):
   ```bash
   python3 tools/neon_replay.py build/sizing/vec_add_fp32-v3 \
     build/b5-watch/a5-snapshot/vec_add_fp32.def build/sizing/vec-replay-highram
   python3 tools/neon_postroute.py extract vec_add_fp32 \
     build/sizing/vec-replay-highram/routed.odb \
     build/sizing/vec_add_fp32-v3/precision.sdc \
     build/sizing/vec-replay-highram/timing
   ```
2. **Close `rmsnorm_lut` 50 MHz setup (`-0.481 ns` / `-1.708 ns`)** across all 9 SKY130 corners with 0 slew/cap/fanout/DRC/LVS/antenna, then pass `make lec` and `make gls-sdf`.
3. **Close C4 incremental `.odb` ECO turnaround gate (`< 10%` of full PnR wall time)** on a non-trivial block (`vec_add_fp32`, `rmsnorm_lut`, or `sdram_ctrl`) using `tools/neon_eco.py` and `tools/neon_route_eval.py`.

---

### P3 — Hierarchical Multi-Macro PnR (`C2`/`C3`) & 16-Bank GF180 SRAM Cluster

1. **Close the 16-macro GF180 SRAM + AutoMBIST cluster (`asic/sram16_gf180/`):**
   * Resolve the remaining `14` slew / `1` cap violations and inspect the `32` Magic `M3.1` + `58` `Via3` markers against isolated macro views vs top-level routing (see `docs/asic-replay.md`).
2. **Scale bottom-up hierarchical hardening (`tools/neon_hier_pnr.py` + `tools/neon_openroad_tile.py`):**
   * Harden `mxdot_gemm_tile` or `gpt_oss_vec_simd` to `.lef` + `.lib` + `.gds` and assemble a **4-tile cluster** with `< 1%` global-routing overflow, 0 DRC, 0 LVS, and closed inter-tile timing.
3. **Run real 16–32 macro placement sweeps (`tools/neon_floorplan.py`):**
   * Benchmark `--backend mpl2` vs `--backend wiremask` (and `--backend autodmp` if a GPU is present) on real routed post-placement HPWL, RUDY congestion, and extracted WNS.

---

### P4 — Closed-Loop Multi-Objective PPA Autotuning (`D2`)

On 32–64+ GB RAM with 8–16 cores, run repeatable multi-trial Optuna NSGA-II / BO sweeps (`tools/neon_autotune.py`, `tools/neon_study.py`, `tools/neon_overnight.py`) against **real** LibreLane/OpenROAD evaluations:
* Target `rmsnorm_lut` (SKY130), `vec_add_fp32` (SKY130/GF180), `mxdot_fma` (GF180/SKY130), and `gpt_oss_top` (SKY130/IHP).
* Audit completed studies with:
  ```bash
  python3 tools/neon_autotune.py audit <study_dir_1> <study_dir_2> --output build/d2-audit.json
  ```
* Feed accumulated real `METRICS2.1` runs back into `tools/neon_predict.py` / `tools/neon_circuit_graph.py` to improve pre-route ML PPA surrogate accuracy.

---

### P5 — Heavy Verification, Coverage Closure (`B4`), & Full-Cluster Formal (`B1`)

1. **Full RTL + Grid + CDC regression with Verilator coverage:**
   ```bash
   source env.sh
   make all
   make neongrid
   make lint-cdc-grid
   make bench-sim-suite
   COVERAGE=1 python3 -m pytest -q tb/
   python3 tools/neon_verif.py
   ```
2. **Full-block post-route formal LEC (`tools/neon_lec.py`)** on large blocks where split-net EQY previously timed out (`vec_add_fp32` `PIPE_STAGES=2`, `rmsnorm_lut`, `rope_yarn`, `gpt_oss_top`).
3. **Full SDF min/max timing-annotated GLS matrix (`tools/run_routed_gls.sh --sdf`)** across all hardened SKY130 signoff blocks (`tt_um_neon_mxdot`, `vec_add_fp32`, `rmsnorm_lut`, `swiglu_pwl64`, `rope_yarn`, `online_softmax_sink`, `kv_cache_ring`, `sdram_ctrl`, `weight_dma`, `layer_sequencer`, `gpt_oss_top`).

---

### P6 — `GLM-5.4` (`NeonLoop-54`) Tier-2 Physical Hardening & Pod Co-Sim

Once the `glm54/` blocks pass Tier-1 CI, a high-RAM workstation is ideal for **Tier-2 physical hardening** (`WP-7.3`) and multi-die simulation (`WP-7.2` / `WP-8.2`):

1. **ASAP7 7 nm routed PnR (`>= 1.5 GHz` extracted STA) & SKY130 GDS** for the largest already-merged W1–W3 macros:
   * `mxdot_dual_tile` (`glm54/rtl/mx/mxdot_dual_tile.sv`) — weight-stationary 2D tile (`R=16 × T=4` MTP lanes)
   * `glm54_vec_simd` (`glm54/rtl/vec/glm54_vec_simd.sv`) — 64-lane streaming FP32 vector SIMD cluster
   * `mla_rope_unit` (`glm54/rtl/attn/mla_rope_unit.sv`) and `dsa_lightning_indexer` (`glm54/rtl/attn/dsa_lightning_indexer.sv`)
   * `loop_gate_unit` & `stage_loop_sequencer` (`W2`)
2. **12-die `GLM-5.4-Mini` autonomous Verilator pod co-simulation (`PP=3 × TP=4`, `WP-7.2`)** once W3–W7.1 land, plus multi-die Perfetto flamegraph stitching (`WP-8.2`).

---

## 4. What Does *Not* Need High RAM (Do Locally / on Low-RAM Machines)

While waiting for a 32–64+ GB machine (or to parallelize work across contributors on standard laptops), prioritize ASIC software, verification, and architecture tooling:

* **Immediate local housekeeping:** Clear disk space on the local drive (restore `>= 20–100 GB` free so automatic checkpoint backups resume) and download/SHA-256 verify the remote IHP detailed-placement checkpoint if still accessible.
* **Formal equivalence & verification tools (`B1`/`B4`):** Per-bit / combinational partitioning in `tools/neon_lec.py`, SymbiYosys unit proofs, and `tools/neon_lint_cdc.py` improvements.
* **SRAM & memory compiler tooling (`W5` / `tools/neon_sram_macro.py`):** OpenRAM / behavioral SRAM macro wrappers, Liberty/LEF generation, and AutoMBIST (`tools/neon_dft.py`) verification.
* **Incremental ECO routing (`C4` / `tools/neon_eco.py`):** Scoped global-route replay, stationary-cell mirror preservation, and netlist/DEF audit checks on small blocks (`e2m1_mul`, `vec_add_fp32`).
* **Timing optimization algorithms (`A5` / `C1`):** Driver sizing heuristics (`tools/neon_sizing.py`), timing violation triage (`tools/neon_triage.py`), e-graph datapath passes (`tools/neon_datapath_opt.py`), and ICG clock-gating passes (`tools/neon_clock_gate.py`).
* **Checkpoint recovery & ASIC dashboard (`tools/neon_checkpoint.py`, `tools/neon_flow_log.py`, `tools/neon_workbench.py`, `tools/neon_trial_report.py`):** Checksummed `.odb`/guide/SDC recovery, cross-machine lock safety, and unified run-status dashboards.
* **Partitioned synthesis & hierarchical physical design (`C2`/`C3`):** Macro abstraction scripts (`write_abstract_lef` / `write_timing_model`) and `tools/neon_floorplan.py` placement algorithms tested on lightweight mock/small-tile netlists.
* **`GLM-5.4` Tier-1 work packages (`glm54/docs/PLAN.md`):** All 17 open W0–W8 RTL, golden-model, formal, and Python tooling packages run comfortably on 8–16 GB RAM (`make glm54-check` + cocotb + SymbiYosys).

---

## 5. Reporting & Artifact Rules

Every high-RAM run submitted back to the repo must follow [WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md) and the Part 2 Rule of Iron:
1. Keep analytical projections, RTL cycle counts, pre-route estimates, and post-route extracted silicon measurements strictly separate.
2. Archive `metrics.json` (METRICS2.1), `resources.json` (peak RSS + wall time), tool/PDK git revisions, and corner STA/DRC/LVS/antenna logs.
3. Never treat exit code `0` alone as signoff — run `python3 tools/neon_signoff.py` and `python3 tools/neon_scorecard.py --verify` before updating docs or claiming closure.
