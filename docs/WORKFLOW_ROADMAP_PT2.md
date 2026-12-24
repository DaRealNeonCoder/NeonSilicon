# NeonSilicon Commercial-Parity EDA & ASIC Roadmap — Part 2

> **Agent instructions:** Follow [NEONSILICON_AGENT_PROMPT.md](NEONSILICON_AGENT_PROMPT.md) before starting work. Claim Part 2 tasks in the **Active Claims** table below (and cross-reference [WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md) so no two sessions touch the same files).
>
> **Companion documents:** [WORKFLOW_ROADMAP.md](WORKFLOW_ROADMAP.md) (Part 1 engineering workflow, cached sim, initial ASAP7 route, and tool baselines) · [ASIC_ARCHITECTURE_ROADMAP.md](ASIC_ARCHITECTURE_ROADMAP.md) (`NeonBolt` & `NeonGrid` microarchitecture) · [plan.md](plan.md) (RTL phases).

---

## 1. Mission & Strategic Shift (Part 1 → Part 2)

**Mission:** Turn NeonSilicon's `$0` open-source toolchain into a **true commercial-style ASIC development suite** — mimicking the workflows, signoff rigor, and PPA optimization loops of **Synopsys** (Fusion Compiler, PrimeTime/PrimePower, VCS/Verdi, Formality, TestMAX, DSO.ai), **Cadence** (Genus, Innovus, Tempus/Voltus, Xcelium, JasperGold, Cerebrus), and **Siemens** (Calibre, Tessent) — so we can measurably improve our real ASICs (`rmsnorm_lut`, `vec_add_fp32`, `gpt_oss_top`, `mxdot_fma`, `grid_acc`, `mxdot_gemm_tile`, `gpt_oss_bolt_top`, and `neongrid_fabric`).

**Why Part 2 is needed:** Part 1 succeeded at standing up rapid architectural exploration, Verilator build caching (`5.52×` speedup), 12 DRC/LVS-clean SKY130 leaf GDS blocks, and an initial 6-tool Python flow (`tools/neon_flow.py`). However, a code-level audit exposes a hard split:

1. **Real physical silicon tools** (`asic/librelane.sh`, `tools/route_grid.sh`, `tb/grid_sim.py`, `formal/*.sby`) are only using **~35% of the commercial-grade features already built into LibreLane 3.0.17, OpenROAD, OpenSTA, Yosys, and Verilator** (e.g., no `USE_SLANG`, no ASAP7 `AO`/`OA`/`LVT`/`SLVT` libraries, no `repair_timing -setup` in `grid_route.tcl`, no ICG clock gating, no SDF back-annotated GLS, no hierarchical ILM/Liberty macro abstraction, no `read_vcd` + `PDNSim` IR drop in the tile flow).
2. **Several newer `tools/neon_*.py` modules are currently analytical proxies or stubs** masquerading as EDA engines (e.g., `neon_synth_opt.py` defaults to a `sha256` hash surrogate; `neon_vcd_power.py` assumes a flat `12 fF/bit` cap and emits invalid RTL-path `get_pins` Tcl; `neon_openroad_tile.py` builds a macro-only stub and only runs `check_views.tcl`; `neon_overnight.py` runs a demo lambda in `neon_flow.py`; `neon_study.py` uses `GridSampler` over 32 analytical rows).

**Part 2 Rule of Iron:** Every upgrade must either **(a) replace a proxy/stub with a real EDA engine pass**, **(b) unlock an unused commercial-parity capability in OpenROAD/OpenSTA/LibreLane/Yosys/Verilator**, or **(c) close a concrete PPA, timing, power, or signoff gap on an actual NeonSilicon ASIC block**. Never blur analytical projections, surrogate predictions, and extracted post-route silicon measurements.

---

## 2. Active Claims (Part 2)

| Item / Track | Owned Files | Agent / Session | Status | Updated (UTC) |
| --- | --- | --- | --- | --- |
| [D2 evidence audit](asic-replay.md) | tools/neon_autotune.py, tools/neon_abo.py and tests | Codex | implemented and tested | 2026-12-23 UTC |
| [Routing progress and timing](asic-replay.md) | route watch, post-route STA, replay, tests | Codex | 18 archived corners and 9 live extraction corners matched on earlier layouts | 2026-12-23 UTC |
| [Physical replay and Colab recovery](asic-replay.md) | ECO, sizing replay, GEMM trials | Codex | 72/72 global guides verified, detailed routing and signoff pending | 2026-12-23 UTC |
| [P1 tooling and trial dashboard](asic-sizing.md) | sizing, PDK, LEC, reporting, tests | Codex | implemented and tested, physical replay and RTL equivalence open | 2026-12-23 UTC |
| [Local ASIC tooling](asic-local-tools.md) | triage, checkpoint recovery, ECO reporting and tests | Codex | done (33 tests passed, routing and speed gates open) | 2026-12-23 UTC |
| [ASIC tooling backlog](asic-tooling-backlog.md) | docs/asic-tooling-backlog.md | Codex | done (planning and A5 snapshot only) | 2026-12-23 01:36 UTC |
| A5 continuation | build/a5_next/ | A5 agent | in progress | 2026-12-18 20:15 UTC |
| C2/C3 continuation | build/c2_sram16/ | cluster agent | in progress | 2026-12-18 20:15 UTC |
| B1/B2 continuation | formal tools and isolated proof builds | formal agent | in progress | 2026-12-18 20:15 UTC |
| D2 live optimizer | tools/neon_autotune.py, tools/neon_abo.py, model/test_neon_autotune.py | coordinator | in progress | 2026-12-18 20:15 UTC |
| B1/B2 routed equivalence and timing GLS | tools/neon_lec.py, tools/run_routed_gls.sh, Makefile | Codex formal agent | partial: tools integrated, three routed EQY passes, GLS matrix open | 2026-12-18 03:19 UTC |
| C2/C3 routed SRAM cluster | tools/neon_hier_pnr.py, tools/neon_openroad_tile.py | Codex hierarchy agent | running: 16 GF180 SRAMs preserved through synthesis and macro checks | 2026-12-18 03:19 UTC |
| C1/B5/D5 real synthesis and parity evidence, C4/D2 turnaround | tools/neon_flow.py, tools/neon_bench_suite.py, tools/neon_scorecard.py | Codex parity agent | partial: 20/24 design-PDK pairs measured and verification passes; weight DMA ICG area and block LEC pass; GPT-OSS ICG power reduction is 26.50% with full-top LEC inconclusive; four GEMM pairs remain active or queued on Colab; commercial ADP unavailable without a license | 2026-12-22 |
| A5, B4 and D1 physical closeout and verification coverage | isolated A5 runs, coverage and DFT evidence, roadmaps | Codex coordinator | partial: three ATPG and two MBIST model checks complete; coverage and RMSNorm routing running | 2026-12-18 03:19 UTC |
| A5 RMSNorm early-select and vector ECO routed validation | `build/rms_early_select/`, vector ECO runs, roadmaps | Codex | partial: vector electrical closure demonstrated; physical gates open; RMSNorm rerun in progress | 2026-12-18 03:04 UTC |
| A5 SKY130 signoff closure follow-up | `asic/vec_add_fp32/`, `docs/vec-add-sky130.md`; RMSNorm investigation (preserve existing config edits); roadmaps | Codex A5 follow-up | partial — CTS run zero fanout, 59 slew; RMSNorm −1.759 ns setup, 107 slew; candidate experiments incomplete | 2026-12-17 |
| D1 Commercial-clean DFT & SRAM MBIST | `tools/neon_dft.py`, `model/test_neon_dft.py` | Hermes Phase D (subagent D1) | done — 34 pytest pass; e2m1_mul 334/334 stuck-at (100%) + TDF 128/128, sync_fifo 2 chains + 100%, AutoMBIST ph1-pass/fault-detect/BISR-repair/ph3-pass (Icarus) | 2026-12-16 20:28:00 |
| D2 Autonomous closed-loop PPA optimizer | `tools/neon_autotune.py`, `tools/neon_study.py`, `tools/neon_overnight.py`, `model/test_neon_autotune.py` | Hermes Phase D (subagent D2) | done — 21 pytest pass + 7 study/overnight compat; real `diagnose` on 4 runs emits knob targets (GRT_ADJUSTMENT, MAX_FANOUT, SYNTH_STRATEGY DELAY 2…) | 2026-12-16 21:17:00 |
| D3 Real ML PPA surrogates & RTL slack annotation | `tools/neon_predict.py`, `tools/neon_circuit_graph.py`, `model/test_neon_predict.py`, `model/test_neon_circuit_graph.py` | Hermes Phase D (subagent D3 + parent) | done — 23 pytest pass + parent-fixed src parsing (Yosys 0.71 `attributes.src`, `line.col` ranges, techmap.v filtering): real ODB extract post_route_extracted, 5 GBM surrogates (cv_r2 0.72 n=21, honest LOO), 12/12 RTL hotspots on vec_add_fp32.sv | 2026-12-16 21:55:00 |
| D4 Interactive debug workbench & GPU sim hook | `tools/neon_workbench.py`, `tb/grid_sim.py`, `model/test_neon_workbench.py` | Hermes Phase D (subagent D4) | done — 52 pytest pass (workbench+cache+verif); real offline `e2m1_mul_workbench.html` (250 KB, 6 badged layers: critical_path/rudy/ir_drop/thermal/signoff/coverage); GEM SIM=gem dispatch w/ honest `unavailable` (fixed contradictory-supply IR bug) | 2026-12-16 21:55:00 |
| D5 Reproducible commercial-reference scorecard | `tools/neon_scorecard.py`, `docs/commercial-reference-scorecard.md`, `model/test_neon_scorecard.py` | Hermes Phase D (subagent D5) | done — 32 pytest pass + `--verify` PASS; 79 rows (44 measured, 6 published_literature cited, 27 unavailable_no_commercial — zero fabricated), exit-criteria gates honestly FAIL/PARTIAL/UNVERIFIED on real data | 2026-12-16 21:55:00 |
| C1 Real synthesis optimizer, ICG clock gating & e-graph datapaths | `tools/neon_synth_opt.py`, `tools/neon_clock_gate.py`, `tools/neon_datapath_opt.py`, `model/test_neon_synth_opt.py`, `model/test_neon_clock_gate.py`, `model/test_neon_datapath_opt.py` | Hermes Phase C (subagent C1) | done — 21 pytest pass; real Yosys+ABC+UCB opt, ICG 98.11% FFs gated (`vec_add_fp32`, LEC PASS), e-graph CSA -20.78% area (LEC PASS_SAT) | 2026-12-16 20:42:00 |
| C2 Hierarchical macro hardening & tile PnR | `tools/neon_hier_pnr.py`, `tools/neon_openroad_tile.py`, `model/test_neon_hier_pnr.py`, `model/test_neon_openroad_tile.py` | Hermes Phase C (subagent C2) | done — 18 pytest pass; real SKY130 `e2m1_mul_asic` hardening (0 DRC, +5.63 ns, `.lef`+`.lib`) + 2x parent read-back (+8.329 ns) | 2026-12-16 20:42:00 |
| C3 Pluggable macro placement hub | `tools/neon_floorplan.py`, `model/test_neon_floorplan.py` | Hermes Phase C (subagent C3) | done — 29 pytest pass; WireMask-BBO -46.19%/-49.56% HPWL & -52.03%/-59.57% RUDY overflow vs ring on 16/32-macro ASAP7, 0 overlaps | 2026-12-16 20:42:00 |
| C4 Incremental `.odb` ECO, local remapping & router benchmark | `tools/neon_eco.py`, `tools/neon_route_eval.py`, `model/test_neon_eco.py`, `model/test_neon_route_eval.py` | Hermes Phase C (subagent C4) | done — 15 pytest pass; real `e2m1_mul_asic` ECO slew 4→0, leakage -41.57%, 0 DRC in 46.3 s; FastRoute benchmarked (`cugr2` unavailable) | 2026-12-16 20:42:00 |
| B2 SDF timing-annotated GLS & X-prop | `tools/run_routed_gls.sh`, `tools/neon_sdf_gls.py`, `model/test_neon_sdf_gls.py` | Hermes Phase B (subagent B2) | done — 26 pytest pass; `vec_add_fp32` ff+ss SDF-GLS & X-prop PASS (0 vio); `rmsnorm_lut` ff+ss SDF + X-prop PASS | 2026-12-16 20:18:00 |
| B3 Vector-driven power, SI crosstalk & PDNSim IR drop | `tools/neon_vcd_power.py`, `tools/neon_mcmm.py`, `tools/neon_power_signoff.py`, `model/test_neon_vcd_power.py`, `model/test_neon_mcmm.py` | Hermes Phase B (subagent B3) | done — 18 pytest pass; real OpenSTA `read_vcd` (3.505 mW), 3-corner MCMM+OCV PASS, OpenRCX 145,582 coupling caps, PDNSim 240 uV (0.01% VDD) PASS | 2026-12-16 20:18:00 |
| B4 Coverage closure pipeline | `tb/grid_sim.py`, `tools/sim_report.py`, `tools/sim_report.html`, `tools/neon_verif.py`, `model/test_neon_verif.py` | Hermes Phase B (subagent B4) | done — 42 pytest pass; real `COVERAGE=1` Verilator (`sync_fifo` 100% line/branch/toggle, `e2m1_mul` 100% line, 98.44% toggle, 2 holes reported) | 2026-12-16 20:18:00 |
| B5 Fixed commercial-benchmark regression suite | `tools/neon_bench_suite.py`, `model/test_neon_bench_suite.py`, `docs/benchmark-suite.json` | Hermes Phase B (subagent B5) | done — 12 pytest pass; 6x4 manifest verified, 2/24 measured + 22/24 honestly unhardened baseline in `docs/benchmark-suite.json` | 2026-12-16 20:18:00 |
| B1 post-route LEC, initial EQY proof | tools/neon_lec.py, Makefile lec target, roadmap | Codex (codex/phase-b1) | in progress | 2026-12-16 18:26:21 |
| A1 ASAP7 multi-corner closure | tools/bench_asap7.sh, tools/bench_grid.sh, tools/route_grid.sh, tools/grid_*.tcl, tools/asap7*, roadmap and README | Codex (codex/asap7-phase-a1) | done (848157c, two-block replay verified) | 2026-12-16 13:27:00 |
| A2 `USE_SLANG` repo-wide | `asic/*/config.json`, `neon_mxdot/syn/synth.tcl` (not the A1-owned ASAP7 scripts) | Hermes Phase A (subagent) | done — 13/13 configs; LibreLane 3.0.17 e2m1_mul gf180mcuD slang run PPA delta 0 vs baseline, synth step 36.6 s → 4.3 s | 2026-12-16 13:56:00 |
| A3 Unified signoff cockpit & METRICS2.1 backbone | `tools/neon_signoff.py`, `model/test_neon_signoff.py`, `tools/neon_flow.py`, `tools/neon_pnr_report.py` | Hermes Phase A (subagent) | done — 14-gate scorecard CLI/API + flow/PnR-report integration; 51 pytest pass; real e2m1_mul & rmsnorm runs FAIL honestly on STA/DRV | 2026-12-16 13:56:00 |
| A4 Static lint / CDC / RDC engine | `tools/neon_lint_cdc.py`, `model/test_neon_lint_cdc.py`, `Makefile` (`lint-cdc`/`lint-cdc-grid`), `.github/workflows/ci.yml` | Hermes Phase A (subagent) | done — pyslang 12.2.0 engine; 9 pytest pass; real async_fifo 0 findings, gpt_oss_soc 30 dead-module warnings, neongrid_fabric 22 (representative scope); wired into `make lint` and CI | 2026-12-16 13:56:00 |
| Part 2 roadmap creation & repo validity audit | `docs/WORKFLOW_ROADMAP_PT2.md` | Antigravity Audit | done | 2026-12-16 01:58:00 |

*(Claim new Part 2 items here before editing files, following [NEONSILICON_AGENT_PROMPT.md](NEONSILICON_AGENT_PROMPT.md).)*

---

## 3. Honest Repo Reality Audit vs. Commercial EDA Suites

| EDA Domain | Commercial Benchmark | What NeonSilicon **Actually** Has Today (Verified) | Real Gaps Blocking Commercial Parity |
| --- | --- | --- | --- |
| **SystemVerilog Frontend & Static Lint / CDC** | SpyGlass, VC SpyGlass, Genus/DC SV frontend | `slang` CLI used only for `grid-lint`; `asic/*/config.json` & `tools/bench_*.sh` use legacy `read_verilog -sv` (`USE_SLANG` is **not enabled** anywhere). No static CDC/RDC checker. | Enable `USE_SLANG: true` in LibreLane & `yosys-slang` in ASAP7 synth; add `pyslang`-based static CDC/RDC/latch/reset-domain & dead-logic linter (`tools/neon_lint_cdc.py`). |
| **Logic Synthesis, Datapath & Clock Gating** | Fusion Compiler / DC (`compile_ultra -gate_clock`), Genus, DesignWare | `tools/bench_asap7.sh` & `bench_grid.sh` load only `SIMPLE + INVBUF + SEQ` in `RVT_TT` (missing `AO`/`OA` complex gates & `LVT`/`SLVT`). `tools/neon_synth_opt.py` defaults to a hash-based fake surrogate. Zero ICG clock gating; no register retiming; no algebraic datapath rewriting. | Load full ASAP7 `AO`/`OA` + multi-Vt libs; wire real Yosys-Slang + ABC/Mockturtle multi-recipe BO (`BOiLS` / Optuna); add automated ICG clock-gating insertion, ABC sequential retiming, and verified e-graph datapath passes (`ROVER`/egglog) for FP32/MXFP4 kernels. |
| **Hierarchical PnR & Macro Abstraction** | Innovus / Fusion Compiler bottom-up ILM / `.lib`+`.lef` hardening | Flat block-level hardening only (`gpt_oss_top` = 98k cells). **Zero hierarchical tile-to-cluster hardening flow.** `tools/neon_openroad_tile.py` only validates `check_views.tcl` on a stub netlist (no PDN, no routing, no RCX). | Build bottom-up hierarchical hardening (`write_abstract_lef` + OpenSTA `write_timing_model` / `.lib`) so hardened tiles (`mxdot_gemm_tile`, `neongrid_tile`) assemble cleanly at cluster/chip top level. |
| **Floorplanning & Macro Placement** | Innovus Mixed-Placer, ICC2, AutoDMP | `tools/neon_floorplan.py` places identical rectangles in a fixed perimeter ring, oblivious to netlist connectivity, multi-size macros, pin access, or congestion. | Upgrade `neon_floorplan.py` to plug into OpenROAD native **`mpl2` (Hier-RTLMP)** first, then add **WireMask-BBO** and GPU **AutoDMP / DREAMPlace 4.0** for >16-macro tiles, plus RUDY congestion feedback and automated PDN strap + halo DRC checks. |
| **CTS, Routing & Physical Timing Closure** | Fusion Compiler, Innovus (`optDesign`, `ccopt`), multi-Vt sizing | SKY130 LibreLane runs 9-corner post-GRT resizer (`rmsnorm_lut` still `-2.071 ns` setup; `vec_add_fp32` still `255` slow-corner slew vio). Standalone ASAP7 `tools/grid_route.tcl` **never runs `repair_timing -setup`**, has **no useful skew**, **no multi-Vt (`LVT`/`SLVT`)**, **no PDN**, and **single-corner TT only**. | Fix `grid_route.tcl` immediately (`repair_timing -setup`, useful-skew CTS, multi-Vt cell libs, PDN, multi-corner STA); add incremental `.odb` ECO loop (`tools/neon_eco.py`) and local physical-context logic remapping (`arXiv:2610.01918`); benchmark `CUGR 2.0` vs. FastRoute on congested tiles. |
| **Signoff STA, SDC Lint, Power, IR & Thermal** | PrimeTime SI/POCV, PrimePower, Voltus, RedHawk-SC | SKY130 LibreLane has 9-corner NLDM STA + static vectorless IR drop. Standalone ASAP7 is 1-corner TT only. `tools/neon_vcd_power.py` uses a flat `12 fF/bit` heuristic and invalid RTL `get_pins` Tcl. No SDC completeness checker, no coupled-cap SI crosstalk check, no POCV/LVF, no real `VCD -> OpenSTA -> PDNSim` vector-driven IR drop loop. | Build `tools/neon_mcmm.py` (ASAP7/SKY130/IHP multi-corner + POCV/LVF + coupled-cap SI crosstalk + `check_timing` SDC lint); replace flat VCD heuristic with real post-route **`read_vcd`/`read_saif` -> OpenSTA power -> OpenROAD `PDNSim` (`analyze_power_grid`)** -> `HotSpot` spatial thermal coupling. |
| **Verification, Coverage, SDF-GLS & Formal LEC** | VCS/Xcelium, Verdi, Formality, JasperGold | Strong Verilator cache (`tb/grid_sim.py`), bit-exact cocotb, and SymbiYosys unit proofs. **Major commercial gaps:** all routed GLS runs are **zero/unit-delay (no SDF)**; no code/toggle/assertion coverage merging; formal RTL-vs-netlist LEC (`equiv.tcl` ABC `dsec`) exists **only** on `neon_mxdot`, not on the other 11+ hardened blocks or post-PnR routed netlists. | Add **SDF back-annotated min/max GLS** (`OpenSTA write_sdf` -> Icarus/Verilator timing sim + X-prop check); add Verilator `--coverage` + `lcov` dashboard in `sim_report.py`; deploy **`kepler-formal` / Yosys EQY** automated RTL-vs-post-route LEC across all hardened blocks; evaluate NVIDIA **GEM** GPU sim for full multi-cluster RTL regressions. |
| **DFT (Scan, ATPG) & SRAM MBIST** | Siemens Tessent, Synopsys TestMAX, Cadence Modus | Only block-specific LFSR/CRC `mxdot_bist.sv`. Zero scan-chain insertion, zero ATPG fault coverage, zero SRAM MBIST/BIRA/BISR. | Build `tools/neon_dft.py` wrapping scan-FF replacement + multi-clock balanced scan stitching (`Fault` flow with **Apache-2.0/MIT SAT-ATPG via CaDiCaL/Kissat**—avoiding non-commercial Atalanta/PODEM) + **`AutoMBIST`** March-algorithm MBIST/BIRA/BISR wrappers paired with `neon_sram_macro.py` / `OpenRAM`. |
| **Autonomous PPA DSE, Telemetry & Debug UI** | Synopsys DSO.ai, Cadence Cerebrus, Verdi / Innovus GUI | LibreLane outputs METRICS2.1 (`final/metrics.json`), but `route_grid.sh`, `neon_openroad_tile.py`, and `neon_flow.py` emit incompatible ad-hoc JSON. `neon_study.py` uses `GridSampler` on analytical rows. `neon_overnight.py` runs a demo evaluator. `neon_circuit_graph.py` is a static depth heuristic. | Standardize **METRICS2.1** across all stages & flows; upgrade `neon_study.py` / `neon_overnight.py` to real multi-objective BO (**Optuna NSGA-II / BoTorch qEHVI**) + **ORFS-agent** closed-loop knob tuning over real LibreLane/OpenROAD runs; add interactive schematic/layout/critical-path/heatmap inspector (`naja-schematic` + `frontier.html` / `neon_pnr_report.py`); train real congestion/timing surrogates on **CircuitNet 3.0 + NeonSilicon METRICS2.1 runs**. |

---

## 4. Ranked Investments (Part 2)

Ordered strictly by **real PPA + signoff ROI per engineering week** on NeonSilicon's actual chips:

| Rank | Investment | Commercial Equivalent | Immediate Impact on Current ASICs | How We Know It Helps (Gate) |
| --- | --- | --- | --- | --- |
| **1** | **Full ASAP7 Cell & Multi-Corner Closure (`AO`/`OA` + `LVT`/`SLVT` + `repair_timing -setup` + Useful Skew + PDN)** | Fusion Compiler / Innovus multi-Vt timing closure | Directly pushes `grid_acc` (`1,941 ps`) & `mxdot_fma` (`1,497 ps`) toward `1.0–1.5 GHz` and closes `rmsnorm_lut` (`-2.071 ns`) & `vec_add_fp32` (`255` slew vio) on SKY130 | Measured extracted `Fmax` jump (`≥ 25%` on ASAP7 blocks), `0` setup/hold/slew vio on `rmsnorm_lut` & `vec_add_fp32`, `0` DRC |
| **2** | **Unified Signoff Cockpit + METRICS2.1 Backbone (`tools/neon_signoff.py`)** | PrimeTime + Calibre signoff checklist & Fusion Data Model telemetry | Eliminates manual log scraping and catches hidden failures (like `vec_add_fp32`'s 255 slew violations) automatically in CI | Every LibreLane, ASAP7 OpenROAD, and tile run emits validated METRICS2.1 JSON and passes/fails an explicit commercial signoff gate table |
| **3** | **Native `yosys-slang` (`USE_SLANG`) + Static Lint / CDC / RDC (`tools/neon_lint_cdc.py`)** | SpyGlass Lint/CDC + commercial SV frontend | Cleans all 12 `asic/*/config.json` + `neongrid_fabric` + `async_fifo` / multi-clock SoC paths; cuts synth RAM/time | `USE_SLANG: true` passes on all blocks with benchmarked runtime/area delta; `neon_lint_cdc.py` catches injected CDC/RDC/latch bugs in pytest |
| **4** | **Post-Route Formal LEC (`kepler-formal` / EQY) + SDF Timing-Annotated GLS** | Synopsys Formality + VCS SDF GLS | Proves RTL == post-PnR routed netlist across all 12+ blocks (including after retiming/ECO/clock gating) and verifies real min/max post-route delays | Automated `make lec` & `make gls-sdf` pass with 0 mismatches and 0 timing/X-prop failures on `tt_um_neon_mxdot`, `vec_add_fp32`, `rmsnorm_lut`, `gpt_oss_top` |
| **5** | **Real Synthesis Optimization: Real-Yosys BOiLS + Automated ICG Clock Gating + Retiming + E-Graph Datapaths** | DC `compile_ultra -gate_clock` + DesignWare datapath + retiming | Cuts dynamic power `25–50%` on `gpt_oss_top`/`neon_mxdot` via ICG; shrinks FP32/MXFP4 datapath delay/area via e-graph (`ROVER`/egglog) + Mockturtle/ABC recipes | Verified post-route power drop with VCD-annotated OpenSTA and `≥ 10%` ADP reduction on FP32/MXFP4 kernels, 100% LEC-proven |
| **6** | **Hierarchical Bottom-Up Macro Hardening (`write_abstract_lef` + `write_timing_model`) + Real Tile PnR** | Innovus / Fusion Compiler hierarchical ILM/abstract SoC flow | Unlocks physical PnR of `mxdot_gemm_tile`, `gpt_oss_vec_simd`, `gpt_oss_bolt_top`, and multi-tile `neongrid_fabric` clusters without OOMing | Hardened tile `.lef`+`.lib`+`.gds` instantiated cleanly in a 4-tile cluster OpenROAD run with 0 DRC, 0 LVS, and closed inter-tile timing |
| **7** | **Real Macro Placement Hub (`OpenROAD mpl2` → `WireMask-BBO` → `AutoDMP`)** | Innovus Mixed-Placer / AutoDMP | Places real weight/KV/activation SRAM banks in `NeonBolt` and `NeonGrid` tiles with low routing overflow and clean PDN channels | Measurable HPWL, global-route overflow (`< 1%`), and extracted WNS improvement over `neon_floorplan.py`'s naive perimeter ring |
| **8** | **Vector-Driven Power, SI Crosstalk, POCV/LVF & Coupled IR-Drop/Thermal (`read_vcd` + `PDNSim` + `HotSpot`)** | PrimeTime SI/POCV + PrimePower + Voltus / RedHawk-SC | Replaces `12 fF/bit` & uniform power guesses with real `gpt-oss-20b` switching activity mapped to extracted post-route parasitics and IR-drop maps | Real OpenSTA `read_vcd` power + `PDNSim` worst-case IR drop (`< 3% VDD`) + coupled `HotSpot` spatial temperature grid + SI crosstalk delta-delay report |
| **9** | **Coverage-Driven Verification Closure (`Verilator --coverage` + Constrained-Random + SVA)** | VCS / Xcelium coverage & Verdi coverage browser | Quantifies functional, line, branch, toggle, and FSM coverage holes across `rtl/` and `neongrid_fabric` | Merged `lcov`/HTML coverage report embedded in `sim_report.py` with `≥ 95%` line/toggle coverage on signoff blocks |
| **10** | **Commercial-Clean DFT & SRAM MBIST (`tools/neon_dft.py` + `AutoMBIST`)** | Siemens Tessent / Synopsys TestMAX | Adds scan chains, multi-clock scan balancing, Apache-2.0/MIT SAT-ATPG (`CaDiCaL`/`Kissat`), and March MBIST/BIRA/BISR on SRAM macros | `> 98%` stuck-at fault coverage on scan-stitched `tt_um_neon_mxdot` / `gpt_oss_top` + LEC pass (`scan_en=0`) + verified MBIST simulation |
| **11** | **Closed-Loop Autonomous PPA Agent (`ORFS-agent` + Multi-Objective BO over Real METRICS2.1)** | Synopsys DSO.ai / Cadence Cerebrus | Automatically tunes synthesis strategy, floorplan util/aspect, placement density, resizer margins, and SDC knobs to close hard blocks like `rmsnorm_lut` and `gpt_oss_top` | Real overnight runs (`neon_overnight.py` + `neon_study.py`) improve post-route Pareto PPA on real blocks within `≤ 24 h` using early-pruning |
| **12** | **Incremental `.odb` Physical ECO + Local Remapping + Interactive Debug UI + ML Surrogates (`CircuitNet 3.0`)** | Innovus/FC ECO + Verdi schematic/heatmap + ML PPA predictors | Fast late-stage timing/slew/DRC fixes without full PnR reruns; visual netlist/critical-path/congestion/IR debug; GPU sim (`GEM`) for full-chip clusters | Post-route incremental ECO closes violations in minutes (`< 10%` of full PnR time); web inspector shows schematic + layout overlays; calibrated ML surrogate `< 10%` error |

---

## 5. Deep Upgrade Tracks: Graduating Stubs & Closing Commercial Gaps

### Track A — Immediate Real-Flow Fixes & "Kill the Fake Surrogates"

Before inventing new algorithms, upgrade the existing scripts so every tool in `tools/` executes real silicon engines and respects the reporting rules:

1. **Fix `tools/bench_asap7.sh`, `tools/bench_grid.sh`, `tools/route_grid.sh`, and `tools/grid_route.tcl`:**
   - Download and pin the remaining ASAP7 NLDM libraries in `tools/route_grid.sh` (SHA-256 verified): **`AO`** (`asap7sc7p5t_AO_RVT_*`), **`OA`** (`asap7sc7p5t_OA_RVT_*`), plus **`LVT`** and **`SLVT`** cell libraries and **`SS` / `FF`** PVT corners (currently only `SIMPLE + INVBUF + SEQ` in `RVT_TT` are loaded!).
   - In `tools/grid_route.tcl`:
     - Add **`repair_timing -setup -setup_margin <ps>`** (pre-CTS and post-GRT, with `-skip_pin_swap` / `-repair_tns 100` options) and enable **`CTS_USEFUL_SKEW`** / post-CTS clock latency balancing.
     - Add **multi-Vt sizing** (synthesize on `RVT`, allow `repair_timing` to swap critical cells to `LVT`/`SLVT`, then run leakage recovery down-swapping non-critical cells back to `RVT`).
     - Add **real PDN synthesis (`pdngen`)**, tapcells/endcaps, filler cells, and `check_antennas` / `repair_antennas`.
     - Emit a **METRICS2.1 JSON** file (`metrics.json`) directly from OpenROAD at every stage (floorplan, global place, CTS, global route, detailed route, extracted STA).
2. **Fix `tools/neon_openroad_tile.py`:**
   - Add `--run-pnr` mode that actually executes `run_tile_pnr.tcl` end-to-end (including `pdngen`, `repair_design`, `repair_timing -setup -hold`, `detailed_route`, `extract_parasitics`, `write_spef`, `analyze_power_grid`, and `write_abstract_lef` + `write_timing_model`).
   - Fix `generate_sdc()` for dual-port SRAMs (`ports == 2`): bind Port A pins exclusively to `clk` and Port B pins to `clk_b`, and emit explicit `set_clock_groups -asynchronous` (or synchronous relationship flag) instead of applying `-add_delay` of both clocks to `[all_inputs -no_clock]`.
   - Support real RTL synthesized netlists (`mxdot_gemm_tile`, `grid_kv_sram`, `gpt_oss_vec_simd`) alongside macro stubs.
3. **Fix `tools/neon_synth_opt.py`:**
   - Deprecate the `sha256` hash formula as `"demo_only"` (explicitly labeled non-physical).
   - Wire `mode="yosys"` to use **`yosys-slang`** (when available), multi-file Liberty lists (`SEQ` + `SIMPLE` + `INVBUF` + `AO` + `OA`), multi-`chparam`, and target delay `-D` sweeps.
   - Replace naive random mutation with **Optuna TPE / NSGA-II** (or Gaussian-Process string-kernel BOiLS) minimizing `(delay_ps, area_um2)` on real Yosys/ABC runs, with parallel worker pools and SHA-256 recipe caching.
4. **Fix `tools/neon_vcd_power.py`:**
   - Add a **`--opensta`** backend that runs OpenSTA's native **`read_vcd -scope <tb_scope>`** / **`read_saif`** directly on a **post-route netlist (`.nl.v`) + extracted `.spef` + multi-corner `.lib`** and calls `report_power -instances` / `report_power -digits 6`.
   - Fix the legacy `generate_opensta_activity_tcl()` bug: map VCD scopes to netlist net names (`get_nets`) rather than passing dot-separated RTL paths to `get_pins`.
   - Label the analytical `cap_ff_per_bit` fallback strictly as `model_kind="analytical_vcd_proxy"` so it is never confused with OpenSTA extracted power.
5. **Fix `tools/neon_overnight.py` & `tools/neon_study.py`:**
   - Replace `optuna.samplers.GridSampler` in `neon_study.py` with selectable samplers: **`grid`** (exact small sweeps), **`nsga2`** / **`motpe`** (Optuna multi-objective), and **`qehvi`** (BoTorch multi-objective BO) with **Hyperband / MedianPruner** early stopping.
   - Replace `_default_demo_evaluator` in `neon_flow.py` / `neon_overnight.py` with pluggable real evaluators: `eval_explore` (analytical), `eval_synth` (Yosys/ABC), `eval_asap7` (`route_grid.sh`), and `eval_librelane` (real 9-corner SKY130/GF180/IHP PnR).
6. **Clarify & Respect `tools/neon_sim.py` vs. `tb/grid_sim.py`:**
   - Keep `tools/neon_sim.py` strictly as the **architectural cycle-level simulator** (`SCALE-Sim` / Platform Architect equivalent) calibrated by `tools/neon_calibrate.py` against real RTL cycle counts from `tb/`.
   - Put all **RTL simulation, Verilator threading, coverage collection, VCD/FST dumping, and GPU RTL simulation (`GEM`)** upgrades into `tb/grid_sim.py` and a new `tools/neon_verif.py` + `tools/sim_report.py` — **not** into `tools/neon_sim.py`.

---

### Track B — Commercial-Grade Frontend, Synthesis & Datapath Optimization

1. **Native `yosys-slang` Migration:**
   - Enable `"USE_SLANG": true` across all `asic/*/config.json` (LibreLane 3.0.17 supports it natively) and switch `tools/bench_asap7.sh`, `tools/bench_grid.sh`, and `neon_mxdot/syn/synth.tcl` to `read_slang` when the plugin is present. Benchmark runtime, peak RAM, and routed area/Fmax deltas in CI.
2. **Automated Integrated Clock Gating (ICG) Insertion:**
   - Commercial compilers cut dynamic power 30–50% by converting registered `if (en) q <= d;` banks (wide buses `≥ 8` bits, e.g., `mxdot_dotpath` shift buffers, `kv_cache_ring`, `rmsnorm_lut` accumulators, `gpt_oss_top` stage registers) into PDK ICG cells (`sky130_fd_sc_hd__dlclkp_*`, ASAP7 `ICG*`).
   - Implement a Yosys pass / synthesis hook (`tools/neon_clock_gate.py` or Yosys `clkbufmap`/custom pass) with configurable minimum flop-bank fanout (`>= 8` bits) + automatic **OpenSTA clock-gating setup/hold checks** (`set_clock_gating_check`) + mandatory post-ICG LEC (`kepler-formal`)!
3. **Sequential Register Retiming & Mockturtle Boolean Optimization:**
   - Add an opt-in **ABC sequential retiming (`retime -M 1`)** + **EPFL Mockturtle** (MIG/XAG/k-LUT + exact synthesis) recipe option in `tools/neon_synth_opt.py`, paired with mandatory **Sequential Equivalence Checking (SEC)** (`kepler-formal` / ABC `dsec`).
   - Evaluate **PruneX**-style resub/mfs2 pruning when synthesis time grows on `> 50k`-cell blocks.
4. **Verified E-Graph Datapath Rewriting (`ROVER` / `egglog`):**
   - Custom arithmetic units (`mxdot_fma`, `grid_acc`, `vec_add_fp32`, `rmsnorm_lut`, `swiglu_pwl64`, `rope_yarn`) lose 15–30% PPA in open-source synthesis because Yosys lacks commercial DesignWare CSA/Booth/Carry-Select datapath inference.
   - Build a targeted e-graph datapath explorer (`tools/neon_datapath_opt.py`) inspired by **ROVER** (Coward et al., CAV 2023) and **E-Syn** (technology-aware e-graph extraction) to rewrite FP32 adders, partial-product trees, and PWL/NR datapaths, gated by **automatic formal equivalence** (SymbiYosys / `kepler-formal`).

---

### Track C — Hierarchical Physical Design, Macro Placement & Incremental ECO

1. **Bottom-Up Hierarchical Macro Hardening (`tools/neon_hier_pnr.py`):**
   - This is the **single biggest architectural unlock** for scaling from 98k-cell `gpt_oss_top` to full `NeonBolt` and 64–256-tile `NeonGrid` chips:
     1. Harden a leaf tile (`mxdot_gemm_tile`, `gpt_oss_vec_simd`, or a 1-cluster `neongrid_tile` with SRAM macros) with fixed pin-track abutment constraints.
     2. Export its physical abstract (`write_abstract_lef`) and characterized multi-corner timing abstract (OpenSTA `write_timing_model` → `.lib`, plus `.gds` & `.spice` for LVS).
     3. Assemble `N` hardened tiles + top-level interconnect/NoC + top-level PDN in a parent OpenROAD/LibreLane run, verifying inter-tile timing and LVS cleanly within `< 16 GiB` RAM.
2. **Pluggable Macro Placement Hub (`tools/neon_floorplan.py` v2):**
   - Keep the fast perimeter ring only as `--backend ring` for early sizing.
   - Add three real placement backends behind one JSON/DEF/Tcl contract:
     - `--backend mpl2` (**OpenROAD native `rtl_macro_placer` / Hier-RTLMP**): zero extra installs, hierarchy + dataflow aware, immediate commercial-grade baseline.
     - `--backend wiremask` (**WireMask-BBO**): fast black-box refinement over netlist hypergraphs + periphery-push cost (**IncreMacro**) to keep central standard-cell corridors open.
     - `--backend autodmp` (**AutoDMP / DREAMPlace 4.0**, GPU via local CUDA or headless Colab/Kaggle): mixed-size analytical placement + multi-objective BO for `> 16` SRAM macros (`NeonBolt` all-SRAM / `NeonGrid` cluster).
   - Couple all backends with **RUDY congestion maps**, automatic halo/channel-width checks, and **pin-access / PDN-strap compatibility checks**.
3. **Post-Placement / Post-Route Incremental Physical ECO Engine (`tools/neon_eco.py`):**
   - Save deterministic binary `.odb` checkpoints after Floorplan, CTS, Global Route, and Detailed Route.
   - Implement an incremental ECO loop (gate resizing, multi-Vt cell swap, buffer insertion/removal, useful-skew adjustment, pin swapping, spare-cell rewiring, and metal-only ECO) operating directly on **OpenDB (`openroad -python`)** + OpenSTA so late-stage setup/hold/slew/DRC fixes run in **minutes** instead of hours.
   - Prototype **Timing-Driven Logic Remapping with Local Physical Context** (`arXiv:2610.01918`) on critical cones inside OpenDB once multi-Vt + Resizer are maxed out (since OpenROAD's Resizer cannot alter Boolean cell decompositions post-placement).
   - Benchmark **CUGR 2.0 / EDGE** vs. OpenROAD FastRoute on congested multi-macro tiles via `tools/neon_route_eval.py`.

---

### Track D — Commercial-Grade Signoff STA, Power, SI, IR Drop & Physical Cockpit

1. **Multi-Corner Multi-Mode Signoff & SDC Linter (`tools/neon_mcmm.py`):**
   - Orchestrate parallel OpenSTA across **PVT × RC corners** (`SS`/`TT`/`FF` × `min`/`nom`/`max` RC) and **modes** (`func`, `scan_shift`, `scan_capture`, `bist`).
   - Run commercial-style **`check_timing` SDC lint** as a hard gate: fail on unconstrained endpoints, missing clock definitions, unclocked registers, combinational loops, missing input/output transitions, or unintended cross-clock paths.
   - Enable OpenSTA native **OCV / AOCV / POCV (`sta_pocv_mode` with LVF)** where library tables exist (or calibrated OCV derates `set_timing_derate -early/-late` where LVF is absent, such as SKY130/ASAP7).
   - Enable **Signal Integrity (SI) / Crosstalk** checks: extract coupled capacitances in OpenRCX (`extract_parasitics -coupling_threshold 0.01`), run OpenSTA crosstalk delta-delay and `report_aggressors` checks.
   - Add **UPF power-intent** support (`read_upf` in OpenROAD) for future multi-voltage/power-gated `NeonGrid` SRAM/compute islands.
2. **Closed-Loop Vector-Driven Power → Dynamic/Static IR Drop → Electro-Thermal (`tools/neon_power_signoff.py`):**
   - Pipeline: `Verilator/Icarus GLS VCD (real gpt-oss-20b trace)` → `OpenSTA read_vcd` on routed `.nl.v` + `.spef` → per-instance dynamic + leakage power → `OpenROAD PDNSim (check_power_grid + analyze_power_grid -vsrc ...)` spatial IR-drop map → `HotSpot` (`tools/neon_chiplet.py`) 2D/3D spatial temperature grid → iterate temperature-dependent leakage & wire resistance back until `< 0.5 °C` convergence!
   - Gate signoff on **`< 3% VDD` static IR drop** (and `< 5%` dynamic/worst-case drop) and verify **Electromigration (EM)** current-density limits on power stripes.
3. **Unified Commercial Signoff Cockpit (`tools/neon_signoff.py`):**
   - Single machine-readable signoff scorecard + HTML report (`metrics.json` in METRICS2.1 format) gating every tapeout candidate on **14 hard commercial signoff checks**:
     1. RTL Lint (`slang` + `verilator -Wall`) = 0 errors/warnings
     2. Static CDC / RDC (`neon_lint_cdc.py`) = 0 unsynchronized crossings
     3. SDC Lint (`check_timing`) = 0 unconstrained endpoints / loops
     4. Functional + Coverage Verification = 100% pass, target coverage met
     5. Formal Unit Properties (`sby`) = 0 counterexamples
     6. Post-Route Formal LEC (`kepler-formal` / `EQY`) = RTL == routed `.nl.v`
     7. Multi-Corner Setup/Hold STA = `WNS ≥ 0` across all PVT×RC corners & modes
     8. Electrical DRV Signoff = `0` max-slew, `0` max-cap, `0` max-fanout violations across all corners *(would have caught `vec_add_fp32`'s 255 slew violations automatically!)*
     9. SI / Crosstalk = 0 glitch / delta-delay violations
     10. SDF Timing-Annotated GLS (min + max corners) = 100% bit-exact, 0 timing violations, 0 X-propagation failures
     11. Physical DRC (`TritonRoute` + `Magic` + `KLayout` + `GDS XOR`) = 0 violations
     12. LVS (`Netgen`) + Antenna (`OpenROAD`) = 0 errors
     13. Power Grid Continuity & IR Drop (`PDNSim`) = 0 disconnected nodes, IR drop `< budget`
     14. DFT / MBIST (for full-chip / DFT-enabled blocks) = `> 98%` stuck-at coverage + MBIST pass

---

### Track E — Commercial Verification, Coverage Closure, Formal Signoff & DFT/MBIST

1. **Static Lint, CDC & RDC Engine (`tools/neon_lint_cdc.py` via `pyslang`):**
   - Build on `pyslang` (official Python bindings to `slang`'s IEEE 1800-2023 elaborated AST) to construct a queryable clock/reset/dataflow graph:
     - Detect every signal crossing between distinct clocks without a recognized 2-FF synchronizer or Gray-coded `async_fifo`.
     - Detect Reset-Domain Crossings (RDC), mixed async/sync reset bugs, inferred latches, width mismatches, and dead/unreachable RTL blocks with zero testbench hits.
2. **SDF Back-Annotated Gate-Level Simulation & X-Prop (`tools/run_routed_gls.sh` v2):**
   - Export min (`ff`) and max (`ss`) `.sdf` files directly from OpenSTA (`write_sdf`) during LibreLane / OpenROAD runs.
   - Upgrade `tools/run_routed_gls.sh` to support `--sdf <corner.sdf>` (running Icarus/Verilator timing-annotated GLS with `$sdf_annotate` and `-gspecify` / timing checks enabled) plus **X-pessimism / uninitialized-register randomization** (`verilator --x-initial unique --x-assign unique`) to catch reset bugs that zero-init hides!
3. **Code, Toggle & Assertion Coverage Closure (`tools/neon_verif.py` + `tools/sim_report.py`):**
   - Add `COVERAGE=1` support in `tb/grid_sim.py` (`verilator --coverage-line --coverage-toggle --coverage-user`), merge `.dat` coverage across tests via `verilator_coverage --write-info`, and render per-module line/branch/toggle/coverpoint heatmaps inside `tools/sim_report.html`.
   - Add constrained-random stimulus generators (`cocotb-coverage` / seeded adversarial corner suites) and SystemVerilog Assertions (`assert`/`cover` properties checked in BOTH simulation and SymbiYosys).
   - When full multi-cluster `neongrid_fabric` RTL simulation outgrows Verilator CPU threading (`--threads` / RepCut), integrate NVIDIA **GEM** (`arXiv:2601.18140`, CUDA GPU cycle-exact RTL simulator) on local GPU or Colab/Kaggle A100 via `tb/grid_sim.py` (`SIM=gem`). *(Do **not** adopt `FoldSim` `arXiv:2611.26472`, which requires a physical FPGA board and violates NeonSilicon's `$0` rule.)*
4. **Universal Post-Route Formal Equivalence Checking (`tools/neon_lec.py`):**
   - Generalize `neon_mxdot/syn/equiv.tcl` into a repo-wide LEC runner (`make lec BLOCK=<name>`) supporting **both** RTL-vs-synthesized and RTL-vs-post-PnR routed `.nl.v` netlists (handling buffer insertion, tie cells, clock tree buffers, scan muxes with `scan_en=0`, and retimed flops).
   - Integrate **`kepler-formal`** (multi-threaded C++ LEC/SEC) alongside **Yosys EQY** and ABC `dsec` so large blocks (`gpt_oss_top` 98k cells, `rope_yarn` 40k cells) prove in minutes instead of timing out.
5. **Commercial-Clean DFT & Automated SRAM MBIST (`tools/neon_dft.py`):**
   - **Scan Insertion & Stitching:** Replace DFFs with scan-DFFs (`sky130_fd_sc_hd__sdfxtp_*` / ASAP7 scan cells), stitch multi-clock balanced scan chains with lockup latches across clock domains, and emit scan-mode SDC constraints (`scan_shift` + `scan_capture`).
   - **Clean-License SAT-ATPG:** Do **not** depend on Atalanta/PODEM bundled in `AUCOHL/Fault` (non-commercial license restrictions). For full-scan netlists, sequential ATPG reduces to combinational fault sensitization — build an Apache-2.0/MIT **incremental SAT-based ATPG engine** backed by **CaDiCaL / Kissat** (targeting stuck-at and launch-on-capture transition-delay faults) with fault collapsing, parallel fault simulation, and STIL/testbench pattern export.
   - **Automated SRAM MBIST / BIRA / BISR:** Integrate **`AutoMBIST`**-style March-C-/March-LR MBIST controller + redundancy wrapper generation directly alongside `tools/neon_sram_macro.py` (and `OpenRAM` macros) so every SRAM bank in `NeonBolt`/`NeonGrid` ships with synthesizable, verified self-test.

---

### Track F — Autonomous Closed-Loop DSE, ML Surrogates & Visual Debug Workbench

1. **ORFS-Agent + Multi-Objective BO Closed-Loop Tuner (`tools/neon_autotune.py`):**
   - Couple real METRICS2.1 stage telemetry from LibreLane/OpenROAD with:
     - **Multi-objective BO (`Optuna NSGA-II` / `BoTorch qEHVI`)** optimizing `(Fmax, area, power)` subject to `0 DRC / 0 hold / 0 slew`.
     - **LLM/Agentic Closed-Loop Flow Optimizer** modeled on **`ORFS-agent` (`arXiv:2506.08332`)**: reads critical paths, congestion reports, and slew/cap failures, diagnoses root causes (e.g., increasing `GRT_RESIZER_SETUP_SLACK_MARGIN`, lowering `FP_CORE_UTIL`, switching `SYNTH_STRATEGY`, adjusting `DESIGN_REPAIR_MAX_SLEW_PCT`, or suggesting RTL pipeline cutpoints), and executes bounded trials with **early pruning** of doomed runs after placement/CTS.
2. **Real Pre-PnR ML PPA Surrogates (`tools/neon_predict.py` + `tools/neon_circuit_graph.py` v2):**
   - Upgrade `tools/neon_circuit_graph.py` to export **OpenDB physical+logical graphs** (matching `CircuitOps` / `CircuitNet 3.0` feature schemas: pin coordinates, RUDY density, cell Liberty delays, fanout, slew) rather than bare Yosys JSON hop counts.
   - Train/fine-tune lightweight GNN / LightGBM surrogates on **CircuitNet 3.0** + NeonSilicon's accumulated real METRICS2.1 runs to predict pre-route WNS, congestion hotspots, and IR-drop risk in seconds — plus **MasterRTL**-style RTL line-level slack annotation to guide RTL designers before synthesis.
3. **Web-Native Schematic, Layout & Heatmap Workbench (`tools/neon_workbench.py` / `frontier.html` / `neon_pnr_report.py`):**
   - Integrate **`naja-schematic`** (lazy hierarchical netlist schematic explorer) + OpenROAD layout snapshots (`gui::dump_png` / KLayout PNG) + critical-path highlighting + RUDY congestion, PDNSim IR-drop, and HotSpot thermal heatmap overlays into a unified offline HTML workbench — delivering a `$0` Verdi/Innovus inspection experience.

---

## 6. Direct Impact Plan for Our Current ASICs

Every Part 2 milestone must prove itself by **measurably upgrading our real hardware blocks**:

| Current ASIC / Block | Known Bottleneck Today | Part 2 Tool / Upgrade Applied | Concrete Target Improvement |
| --- | --- | --- | --- |
| **`rmsnorm_lut`** (SKY130) | `-2.071 ns` worst setup slack (`116` setup vio, `1,249` slew vio) at 50 MHz | `USE_SLANG` + real Yosys/ABC recipe search (`neon_synth_opt`) + e-graph/retiming on NR datapath + `ORFS-agent` knob tuning + `neon_eco.py` | **Close 9-corner 50 MHz (`WNS ≥ 0`, `0` slew vio)**, pass `kepler-formal` LEC + SDF GLS |
| **`vec_add_fp32` (`PIPE=2`)** (SKY130) | Setup/hold closed at 50 MHz, but **`255` slow-corner max-slew violations** remain | `neon_eco.py` incremental post-GRT DRV/slew buffer repair + `neon_signoff.py` DRV gate + SDF GLS | **0 slew / 0 cap violations across all 9 corners** without losing `+0.764 ns` setup closure |
| **`gpt_oss_top`** (SKY130, 98k cells) | Only `39.4 MHz` worst SS corner (`+4.837 ns` TT), no ICG clock gating, no post-route LEC, no SDF GLS | Automated ICG clock gating (`neon_clock_gate.py`) + `USE_SLANG` + `neon_autotune.py` + `kepler-formal` LEC + `read_vcd` OpenSTA power + `PDNSim` IR drop | **Close 50 MHz SS**, **≥ 25% dynamic power drop** (VCD-measured), **100% LEC + SDF GLS + IR signoff** |
| **`grid_acc` & `mxdot_fma`** (ASAP7 7 nm) | `1,941 ps` (`515 MHz`) and `1,497 ps` (`668 MHz`) — far from `1.5 GHz` (`667 ps`); only `SIMPLE+INVBUF` RVT TT, no setup repair | Full ASAP7 `AO`+`OA`+`LVT`+`SLVT` + `repair_timing -setup` + useful-skew CTS + ABC retiming / e-graph carry-save trees | Push extracted multi-corner ASAP7 `Fmax` to **`≥ 1.0–1.5 GHz`** with 0 DRC and multi-corner (`SS`/`TT`/`FF`) signoff |
| **`weight_dma_burst` & `grid_hbm_dma`** | FIFOs/RAMs synthesize into `4,096+` FFs / distributed RAM | Replace register-array buffers with real `neon_sram_macro.py` / `OpenRAM` banked SRAM macros + `AutoMBIST` wrappers + `mpl2` macro placement | **`> 50%` area & power reduction**, clean macro-based OpenROAD PnR on SKY130 & ASAP7 |
| **`mxdot_gemm_tile` & `gpt_oss_vec_simd`** | Verified in RTL/formal, **never hardened to GDS** | Hierarchical macro hardening (`neon_hier_pnr.py`) producing hardened `.gds` + `.lef` + `.lib` timing abstracts on ASAP7 | Real extracted tile `Fmax`, area, and VCD-annotated `tok/s/W` replacing proxy estimates in `neonBench`/`neonExplore` |
| **`neongrid_fabric` (Cluster) & `gpt_oss_bolt_top`** | Architectural projections only; no physical cluster PnR | Bottom-up hierarchical 4-tile cluster PnR with `mpl2`/`AutoDMP` SRAM macro placement, `PDNSim` IR drop, `HotSpot` thermal, and `neon_lint_cdc.py` CDC signoff | First physically routed multi-macro cluster on ASAP7 feeding true silicon constraints back into `neon_explore.py` |

---

## 7. Phased Implementation Roadmap (Execute in Order)

### Phase A — Commercial Baseline Hardening & Quick PPA Wins (Weeks 1–3)
*Goal: Unlock all dormant commercial-grade capabilities in LibreLane 3.0.17, OpenROAD, OpenSTA, and Yosys, and close open violations on existing SKY130/ASAP7 blocks.*

- [x] **A1. Full ASAP7 Flow Upgrade (`tools/route_grid.sh`, `tools/grid_route.tcl`, `tools/bench_asap7.sh`, `tools/bench_grid.sh`):** merged from `codex/asap7-phase-a1` (848157c): SHA-256-pinned AO/OA + LVT/SLVT + SS/FF ASAP7 libraries, `repair_timing -setup`, useful-skew CTS, multi-Vt sizing, `pdngen`, METRICS2.1 `metrics.json`; both blocks pass router DRC and extracted setup/hold at TT/SS/FF (TT Fmax +38.9% / +35.4%).
- [x] **A2. Enable `USE_SLANG` Repo-Wide:** `"USE_SLANG": true` is on all 13 `asic/*/config.json`; `neon_mxdot/syn/synth.tcl` uses yosys-slang `read_slang` when present (fallback `read_verilog -sv`). *(ASAP7 scripts owned by A1 `codex/asap7-phase-a1` — not touched here.)*
- [x] **A3. Unified Signoff Cockpit (`tools/neon_signoff.py`):** METRICS2.1 validation + 14-gate scorecard (PASS/FAIL/SKIPPED/MISSING, `measurement_kind` on every record, fail-closed gates); integrated into `neon_pnr_report.py` (dashboard section, `--scorecard`) and `neon_flow.py` (always writes `signoff_scorecard.json` + `signoff_report.html`).
- [x] **A4. Static Lint & CDC/RDC Engine (`tools/neon_lint_cdc.py`):** `pyslang` 12.2.0 elaborated-AST engine implemented and run on `async_fifo`, `gpt_oss_soc`, `neongrid_fabric`; wired into `make lint` via `lint-cdc` (`async_fifo` + `gpt_oss_soc`, ~8 s; full `neongrid_fabric` opt-in as `lint-cdc-grid`, ~193 s) and into GitHub CI (`ci.yml` installs `pyslang` into the OSS CAD Suite Python; `make all` → `make lint` runs it).
- [~] **A5. Close Open SKY130 Signoff Violations:** *Partial (2026-12-16).* `vec_add_fp32` (`vec_clean50`, USE_SLANG+PIPE_STAGES=2): 0 setup / 0 hold all 9 corners (WNS +1.046 ns, hold +0.177 ns), max-slew 48→61, max-fanout 117→1, max-cap 0, DRC/LVS/antenna/XOR 0; 61 slow-corner slew vio remain. `rmsnorm_lut` (`rms_a5_final`): setup −2.547→−1.708 ns (314 vio), slew 1781→175, fanout 493→0, cap 14, hold 0, DRC/LVS/antenna/XOR 0; setup and DRV still open. See `docs/vec-add-sky130.md` / `docs/rmsnorm-sky130.md` §Part 2 A5.

### Phase B — Signoff Trust: Post-Route LEC, SDF-GLS, Real VCD Power & Coverage (Weeks 4–8)
*Goal: Reach true tapeout-grade verification and signoff confidence across all hardened blocks.*

- [ ] **B1. Universal Post-Route Formal LEC (`tools/neon_lec.py`):** Integrate `kepler-formal` + Yosys EQY + ABC `dsec`; prove RTL == post-route `.nl.v` across all 12+ hardened blocks (`make lec`).
- [x] **B2. SDF Timing-Annotated GLS & X-Prop (`tools/run_routed_gls.sh` v2, `tools/neon_sdf_gls.py`):** OpenSTA `write_sdf` min/max `.sdf` emission + Icarus `-gspecify` `$sdf_annotate` GLS + Verilator `--x-initial unique --x-assign unique` X-prop; verified PASS on `vec_add_fp32` (`ff`+`ss` 0 timing vio, X-prop 4/4) and `rmsnorm_lut` (`ff`+`ss` SDF + X-prop 4/4).
- [x] **B3. Real Vector-Driven Power, SI Crosstalk & PDNSim IR Drop (`tools/neon_vcd_power.py` v2, `tools/neon_mcmm.py`, `tools/neon_power_signoff.py`):** Native OpenSTA `read_vcd` power (3.505 mW on `tt_um_neon_mxdot`), 3-corner MCMM + OCV + `check_setup` SDC hard-gate, OpenRCX coupled-cap SI crosstalk (7,281 nets / 145,582 coupling caps), OpenROAD PDNSim (`VPWR` 240 µV = 0.01% VDD) + 2D thermal coupling.
- [x] **B4. Coverage Closure Pipeline (`tb/grid_sim.py`, `tools/neon_verif.py`, `tools/sim_report.{py,html}`):** `COVERAGE=1` Verilator line/branch/toggle/user collection with distinct cache keys, `verilator_coverage` LCOV merge + hole detection, and offline HTML coverage heatmaps (`sync_fifo` 100%, `e2m1_mul` 100% line / 98.44% toggle with 2 toggle holes).
- [x] **B5. Fixed Commercial-Benchmark Regression Suite (`tools/neon_bench_suite.py`, `docs/benchmark-suite.json`):** Locked 6-design × 4-PDK METRICS2.1 collector/comparator/verifier with honest `unhardened` tracking (2/24 measured, 22/24 unhardened).

### Phase C — Synthesis Depth, Hierarchical Tile PnR & Macro Placement (Months 3–4)
*Goal: Scale NeonSilicon physically to multi-macro tiles and multi-tile clusters with commercial-grade synthesis and floorplanning.*

- [x] **C1. Real Synthesis Optimizer, ICG Clock Gating & E-Graph Datapaths (`tools/neon_synth_opt.py` v2, `tools/neon_clock_gate.py`, `tools/neon_datapath_opt.py`):** Real Yosys-Slang + ABC + Liberty TPE/UCB recipe search, automated ICG insertion (`98.11%` FFs gated on `vec_add_fp32`, Yosys LEC PASS), and equality-saturation e-graph datapath rewriting (`-20.78%` SKY130 area, Yosys LEC PASS_SAT).
- [x] **C2. Hierarchical Macro Hardening (`tools/neon_hier_pnr.py` + `tools/neon_openroad_tile.py` v2):** End-to-end OpenROAD hardening with PDN, `repair_timing`, OpenRCX, `write_abstract_lef`, and `write_timing_model`; verified live on SKY130 `e2m1_mul_asic` (`0` DRC, `+5.630 ns` setup, `.lef`/`.lib` emitted) and 2× parent cluster read-back (`+8.329 ns` cross-macro setup).
- [x] **C3. Pluggable Macro Placement Hub (`tools/neon_floorplan.py` v2):** Pluggable `ring`, `wiremask_bbo` (+ IncreMacro), `mpl2` (`rtl_macro_placer`), and `autodmp` (Bookshelf/config adapter); WireMask-BBO cut HPWL by `46.19%`/`49.56%` and RUDY overflow by `52.03%`/`59.57%` vs `ring` on 16/32-macro ASAP7 clusters (0 overlaps).
- [x] **C4. Incremental `.odb` ECO & Local Physical Remapping (`tools/neon_eco.py`, `tools/neon_route_eval.py`):** Real OpenROAD `.odb` incremental ECO (`e2m1_mul_asic` max-slew `4→0`, leakage `-41.565%`, `0` DRC in `46.3 s`) and FastRoute vs CUGR 2.0 router benchmark harness.

### Phase D — DFT/MBIST, Autonomous PPA Agents, Debug UI & Scale-Out (Months 5–9)
*Goal: Close the final gaps with Tessent/TestMAX, DSO.ai/Cerebrus, Verdi, and full-chip verification.*

- [x] **D1. Commercial-Clean DFT & SRAM MBIST (`tools/neon_dft.py`):** Scan-FF substitution, multi-clock balanced scan stitching with lockup latches + SDC/STIL, MIT-licensed SHA/CDCL SAT-ATPG (stuck-at + transition-delay; e2m1_mul 334/334 stuck-at = 100%, TDF 128/128, sync_fifo balanced chains 39/38 + 100%), and `AutoMBIST` March-C- BIRA/BISR wrappers verified against `neon_sram_macro.py` conventions (healthy PASS → injected stuck-at DETECT → BISR repair PASS, Icarus-simulated).
- [x] **D2. Autonomous Closed-Loop PPA Optimizer (`tools/neon_autotune.py`, `tools/neon_study.py` v2, `tools/neon_overnight.py` v2):** Multi-objective BO (zero-dependency pure-Python NSGA-II + hypervolume, Optuna NSGA-II-if-installed) + early pruning + bounded overnight budgets; `ORFS-agent`-style `diagnose` over real METRICS2.1 runs (on `vec_add_fp32`, `rmsnorm_lut`, `sdram_ctrl`, `e2m1_mul`) emits concrete LibreLane knob targets (GRT_ADJUSTMENT, MAX_FANOUT_CONSTRAINT, SYNTH_STRATEGY DELAY 2…).
- [x] **D3. Real ML PPA Surrogates & RTL Slack Annotation (`tools/neon_predict.py`, `tools/neon_circuit_graph.py` v2):** OpenDB/CircuitOps feature-graph export (real `.odb`; `post_route_extracted`), pure-Python GBM/ridge surrogates trained on real METRICS2.1 runs (honest Leave-One-Out CV on 21 samples, cv_r2 0.72), MasterRTL-style pre-synthesis RTL line-level slack annotation (12/12 hotspots on real `vec_add_fp32.sv`, ranked by logic-depth criticality; `pre_route_estimate`).
- [x] **D4. Interactive Debug Workbench & GPU Full-Chip Sim:** `tools/neon_workbench.py` offline HTML dashboard (hierarchical SVG netlist explorer + Critical Path/RUDY/PDNSim-IR/HotSpot-thermal overlay canvas with per-layer `measurement_kind` badges + 14-gate signoff strip; 250 KB real `e2m1_mul` workbench generated); NVIDIA GEM (`arXiv:2601.18140`) wired into `tb/grid_sim.py` (`SIM=gem`) with honest availability probing (never fakes GPU runs).
- [x] **D5. Reproducible Commercial-Reference Scorecard (`tools/neon_scorecard.py` + `docs/commercial-reference-scorecard.md`):** 79-row reproducible scorecard over all real runs evaluating the 5 Commercial-Parity Exit gates (real-data-only statuses), 6 cited published-tool references (`published_literature`), 27 honest `unavailable_no_commercial_license` rows (zero fabricated numbers), and a `--verify` stale-data gate (exit 0 verified).

---

## 8. Explicit Anti-Goals & Sequencing Guardrails (Do Not Waste Time On)

1. **No custom GPU STA (Arnoldi), GPU Maze Routing (`GAMER`), or 3D-IC STA (`HeteroSTA3D`) before Phase C/D:** Our current blocks are `5k–200k` cells where single-die multi-corner PPA, multi-Vt, ICG, and hierarchical tile PnR dominate by an order of magnitude. Revisit GPU STA/routing only when flat partitions exceed `> 1M` cells or multi-die 3D-IC physical layout starts.
2. **No `FoldSim` (`arXiv:2611.26472`) integration:** FoldSim is an FPGA-emulation folding compiler requiring physical FPGA hardware, violating NeonSilicon's `$0` no-board rule. Use cached Verilator + `--threads` + NVIDIA **GEM** (CUDA GPU) instead.
3. **No hand-coded Python Lagrangian-Relaxation sizer before maximizing OpenROAD's C++ Resizer + Multi-Vt + Useful Skew:** Wrap and exhaust native OpenROAD C++ engines first (per Rule #2 of [NEONSILICON_AGENT_PROMPT.md](NEONSILICON_AGENT_PROMPT.md)); only build Python/C++ OpenDB extensions for what OpenROAD fundamentally lacks (e.g., local post-placement Boolean remapping, custom multi-Vt leakage recovery, or automated ICG).
4. **No non-commercial ATPG binaries:** Never bundle Atalanta/PODEM (non-commercial license terms) into NeonSilicon's DFT flow; use Apache-2.0/MIT SAT solvers (`CaDiCaL`/`Kissat`) for clean commercial-parity ATPG.
5. **Never hide proxies behind silicon-sounding names:** Every tool output JSON must explicitly declare `"measurement_kind": "analytical_proxy" | "ml_surrogate" | "pre_route_estimate" | "post_route_extracted"` so dashboards, CI gates, and autonomous agents never confuse estimates with tapeout signoff.

---

## 9. Commercial-Parity Exit Criteria

### Current checkout gaps (2026-12-17 UTC audit)

- **SKY130 signoff:** A5 remains partial: `vec_add_fp32` has 61 slow-corner slew and 1 fanout violation; `rmsnorm_lut` has −1.708 ns worst setup slack, 314 setup, 175 slew and 14 capacitance violations in the recorded A5 runs. Both require clean nine-corner signoff at 50 MHz.
- **Formal and GLS:** B1 remains in progress on a separate branch; this checkout lacks the universal LEC runner and `make lec` / `make gls-sdf` targets. The recorded `rmsnorm_lut` evidence covers SDF generation and X-prop, not a completed min/max SDF-GLS run; the four-design acceptance gate is not established.
- **Physical hierarchy:** The real demonstration is a leaf and two-macro parent read-back. The 16/32-macro placement benchmarks are analytical; the required routed 16–32 SRAM-macro cluster with physical signoff remains unproven.
- **Coverage, DFT, optimization and parity:** Small-block coverage and ATPG do not establish the exit gates for all signoff blocks and SRAM macros. ECO has no full-PnR timing baseline for the <10% target; commercial ADP comparison is unavailable. The benchmark manifest records only 2 of 24 design–PDK pairs measured.

**A5 follow-up:** `vec_codex_grt25` enabled post-global-route design repair with a 25% slew margin, keeping the other baseline settings. The repair completed, but the run was stopped during detailed routing under WSL memory pressure (283 MB available, other OpenROAD work also running). Router violations were provisional (803 → 422 → 262); no final extracted timing, DRV or physical signoff was produced. Retry with adequate free memory using `bash asic/librelane.sh librelane -p sky130A -j 1 -c DRT_THREADS=2 -c RUN_POST_GRT_DESIGN_REPAIR=true -c GRT_DESIGN_REPAIR_MAX_SLEW_PCT=25 --run-tag <new-tag> asic/vec_add_fp32/config.json`. The existing uncommitted RMSNorm config differs from the documented A5 baseline and was preserved.

**A5 retry (2026-12-17):** Resumed `vec_codex_grt25` from detailed routing after WSL memory became available. The flow completed and extracted worst setup +0.822634 ns, worst hold +0.175382 ns, 60 max-slew violations, 1 max-fanout violation and 0 max-cap violations. Setup and hold violations were zero across nine corners; route DRC, Magic/KLayout DRC, LVS, XOR and antenna checks were zero. Baseline `vec_clean50` had +1.046 ns setup, +0.177 ns hold, 61 slew and 1 fanout violation. This setting does not close A5 and reduces setup margin; it was not adopted. The fanout violation is CTS root `clkbuf_0_clk/X` (16 loads versus 10); worst slew is `_2424_/Y` (1.385 ns versus 0.75 ns). Targeted repair remains under investigation.

An isolated generic slow-corner DRV ECO (`python3 tools/neon_eco.py --run-dir asic/vec_add_fp32/runs/vec_codex_grt25 --corner ss --mode drv --slew-margin 15 --timeout 300 --out-dir build/vec_a5_eco15`) timed out after 300 seconds without producing post-ECO metrics or an output ODB. No closure is claimed. Next investigate the shared high-load nets and CTS root with bounded targeted changes, followed by nine-corner and physical verification.

**CTS follow-up:** `vec_a5_cts8d50` completed 80/80 stages with `CTS_SINK_CLUSTERING_SIZE=8` and `CTS_DISTANCE_BETWEEN_BUFFERS=50`. Extracted fanout violations fell from 1 to 0, slew from 61 to 59, worst setup improved from +1.046 to +1.22348 ns, and worst hold was +0.17247 ns. DRC/LVS/antenna passed. Slew closure remains open; these overrides have not been adopted in the baseline config.

**RMSNorm density/margin follow-up:** `rms_a5_density3848` was stopped after repeated post-CTS resizer rollback while chasing the 0.8 ns margin; its best intermediate state was not checkpointed. The separate `rms_a5_margin03` run used the existing uncommitted 38/48 utilization/density config and `PL_RESIZER_SETUP_SLACK_MARGIN=0.3`, completed routing and emitted final metrics: worst setup −1.75948 ns (307 setup violations across corners), worst hold +0.16869 ns (0 hold violations), 107 worst-corner slew and 0 fanout violations. Router, Magic and KLayout DRC, LVS and antenna metrics are zero. Compared with `rms_a5_final` (−1.708 ns, 314 setup, 175 slew), slew improved but setup remains open and slightly worse. No signoff closure is claimed.

**Targeted experiments:** A single input-driver replacement on the vector CTS candidate was legalized and rerouted in `build/vec_target_eco`. Like-for-like max-SS/max-RC STA reduced slew-violating pins 59→57 but worsened worst slew 0.861→0.890 ns (limit 0.750 ns); nine driver outputs remain. The candidate is not adopted. An isolated RMSNorm early-select RTL candidate passed its existing two cocotb tests and selector invariants; EQY proved 154/156 partitions, leaving multiplier-operand partitions unproved due to state cutpoints. A manually extracted operand proof is not full source-level equivalence, and no timing improvement has yet been established.

Follow-up RMSNorm source-derived operand assertions passed induction, complementing the 154 EQY partitions; this is compositional evidence, not an end-to-end EQY pass. Matched typical-corner Yosys/ABC synthesis estimated delay 14,697.82→14,443.50 ps and area 29,936.21→29,537.08 µm². The isolated candidate and prepared physical configuration are in `build/rms_early_select`; no routed result exists. A nine-driver vector ECO was started in `build/vec_multi_eco`, but no final result is available. Both blocks remain short of A5 signoff.

The scorecard verifier checks the harvested claims and report freshness; a verifier PASS does not mean the exit criteria pass. See [commercial-reference-scorecard.md](commercial-reference-scorecard.md).

Checkout verification in WSL ran `python3 -m pytest -q model/test_neon_*.py` (453 passed, 2 skipped). The 24-pair benchmark manifest verified successfully. The scorecard verifier exited 1 because the generated Markdown differed from a fresh render.

#### Ranked work remaining

1. **A5 SKY130 signoff.** At 50 MHz, the CTS candidate leaves 59 vector-adder slew violations, with zero fanout and capacitance violations. The matched RMSNorm margin candidate leaves 307 setup violations (worst slack -1.75948 ns), 107 slew and 18 capacitance violations. Both runs have zero routed DRC, LVS and antenna errors. Close the electrical gates and repeat block-level verification on the accepted netlists.
2. **B1 and B2 signoff coverage.** Integrate the B1 branch (`922a382`), which records three routed EQY passes, then extend routed equivalence across the hardened inventory and add the SDF-GLS make entry point. Repeat RMSNorm min/max SDF-GLS and finish the four-design acceptance matrix. The fast-corner run passed both functional cases but logged one non-diode SDF error, and the slow-corner run ended prematurely. Extend vector-driven power, SI, IR and thermal evidence across the signoff set.
3. **C2 and C3 physical hierarchy.** Route a real 16 to 32 SRAM-macro cluster and verify overflow below 1%, DRC, LVS and antenna. Leaf hardening, two-macro STA and analytical placement results establish earlier milestones.
4. **B4 and D1 verification and testability.** Demonstrate at least 95% merged line/toggle coverage and over 98% stuck-at coverage across the respective signoff designs, and verify MBIST on every SRAM macro.
5. **C4 and D2 turnaround.** Measure matched repair and full-PnR wall times for the 10% ECO gate, and demonstrate a bounded real post-route Pareto search within 24 hours.
6. **C1, B5 and D5 parity evidence.** The [scorecard](commercial-reference-scorecard.md) now lists the measured design/PDK pairs and their timing results. Recheck the [archived physical metrics](evidence/b5/README.md) with `python3 tools/neon_bench_suite.py verify --snapshot docs/benchmark-suite.json --evidence-root docs/evidence/b5`. The [clock-gating measurements](evidence/c1/README.md) include three block-level equivalence passes and a 26.501% post-synthesis dynamic-power reduction on a two-layer GPT-OSS trace. Full-top equivalence and post-route power remain open. Commercial ADP remains `unavailable_no_commercial_license`.

#### A5 routed validation

The nine-driver vector ECO in `build/vec_multi_eco_replay` rerouted with 0 router DRC errors. Extracted OpenRCX/OpenSTA timing across the nine original PVT/RC combinations gave +1.08642 ns worst setup and +0.17113 ns worst hold. Max-RC slow-corner slew violations fell from 59 to 15, with a worst transition of 0.83673 ns against the 0.75000 ns limit. The nominal- and min-RC slow corners each had 6 slew violations. All other corners had zero slew violations, and all nine had zero cap and fanout violations. The starting ODB came from the earlier single-driver ECO, itself based on `vec_a5_cts8d50`. The replay directory contains the ECO Tcl, rerouted netlist, ODB, extraction Tcl, SPEFs and per-corner STA logs.

The next vector ECO (`build/vec_three_driver_eco`) upsized the three drivers of the 15 remaining violators. It rerouted with 0 router DRC errors. Extracted worst setup was +1.11751 ns and worst hold was +0.17271 ns across all nine corners, with zero capacitance and fanout violations. Only six max-RC slow-corner pins still exceeded the slew limit, all on the net driven by `_3184_/Y`. Worst slew was 0.75882 ns.

Upsizing `_3184_` in `build/vec_final_driver_eco` closed all slew, capacitance and fanout violations across nine extracted corners. Its LibreLane post-route checkpoints (`vec_a5_eco_signoff` and `vec_a5_eco_physical`) confirmed +0.99031 ns worst setup and +0.17264 ns worst hold at 50 MHz with 0 setup/hold violations. Functional routed GLS passed 2/2. Router DRC, LVS and XOR were zero, but the external decks reported 228 Magic DRC markers and 52 KLayout metal-3 minimum-area errors, and antenna checking found one net/pin violation. The candidate remains provisional.

The physical routing follow-up (`build/vec_physical_repair`, LibreLane run `vec_a5_eco_route_repair`) used a conservative 0.28 square-micron router-side metal-3 area margin and post-route antenna repair. It restored zero antenna violations, with zero router DRC and LVS errors and 2/2 routed GLS passes. Final extracted timing was +1.08471 ns setup and +0.17469 ns hold, with zero setup, hold, cap and fanout violations. Seven slow-corner slew violations returned on the `input480` net (worst extracted transition 0.75181 ns in the standalone corner replay). The same physical output reported 205 Magic DRC markers, 47 KLayout metal-3 minimum-area errors and 3 GDS XOR differences. Closing the external-deck minimum-area markers and XOR differences, then rechecking the remaining slew net, is the next vector-adder signoff work.

The isolated RMSNorm early-select run used the same resolved 50 MHz settings as `rms_a5_margin03` apart from source and design directory paths. The first attempt ended during post-CTS setup repair, before detailed routing. The run resumed from the preceding STA checkpoint as `rms_early_select_a5_resume`; logs and snapshots are under `build/rms_early_select`.

| Domain | Commercial-Parity Target Gate |
| --- | --- |
| **Synthesis & Datapath** | Within `5–10%` of commercial reference ADP on ASAP7/SKY130/IHP benchmarks (`USE_SLANG` + full `AO`/`OA` + multi-Vt + ICG + BOiLS/e-graph); `≥ 25%` dynamic power drop on `gpt_oss_top` via ICG. |
| **Hierarchical PnR & Macro Placement** | Automated bottom-up tile hardening (`.lef`/`.lib`/`.gds`) + cluster assembly with `0` DRC, `0` LVS, `0` antenna, and `< 1%` global routing overflow on `≥ 16–32` SRAM macro designs (`mpl2` / `WireMask-BBO` / `AutoDMP`). |
| **Signoff Confidence (14-Gate Cockpit)** | `0` setup/hold/slew/cap/fanout violations across all PVT×RC corners & modes, `0` SDC `check_timing` errors, `0` CDC/RDC violations, `100%` post-route formal LEC pass (`kepler-formal`), min/max **SDF-annotated GLS** pass, SI crosstalk clean, and vector-driven `PDNSim` IR drop `< 3% VDD` + coupled `HotSpot` thermal within `Tj_max`. |
| **Verification & Testability (DFT)** | `≥ 95%` merged line/toggle coverage on signoff blocks; `> 98%` stuck-at fault coverage via automated scan stitching + Apache-2.0/MIT SAT-ATPG; verified `AutoMBIST` on all SRAM macros. |
| **Turnaround Time & Autonomy** | Incremental `.odb` ECO closes late timing/slew fixes in `< 10%` of full PnR time; autonomous `ORFS-agent` + BO DSE finds Pareto-optimal post-route PPA within `≤ 24 h` on a single workstation/GPU node. |

---

### Parallel continuation

- **A5.** The RMSNorm early-select retry has passed CTS and global routing and entered post-global-route timing repair. No final routed result is available in `build/rms_early_select/a5_resume.log`.
- **B1/B2.** Integrated the EQY, ABC dsec and Kepler frontends and added `make lec` and `make gls-sdf`. Routed EQY passed for `e2m1_mul_asic`, `layer_sequencer` and `weight_dma`. The `tt_um_neon_mxdot` proof reached ABC PDR and exhausted its 300-second budget. The local `gpt_oss_top` checkpoints lack a final routed netlist. Added a narrow Icarus compatibility fix for the zero-delay RMSNorm tie-low alias and fail-closed handling of other annotation errors. The complete GLS acceptance matrix is pending. Logs are under `build/roadmap_b1` and `build/roadmap_b2`.
- **C2/C3.** Started a real GF180D 4-by-4 cluster of sixteen 64-by-8 SRAMs using native LEF, GDS, SPICE and corner Liberty views. All sixteen macros survived synthesis and the macro check. Detailed routing and the physical gates remain pending. The PDK behavioral model has an Icarus timing elaboration blocker. See `build/c2_sram16/flow_v2.log`.
- **B4/D1.** Layer sequencer detected 592/602 stuck-at faults (98.34%, 59 vectors) weight DMA detected 1,584/1,584 (100%, 56 vectors), and SDRAM control detected 3,234/3,234 (100%, 86 vectors) on synthesized generic scan designs. Icarus passed healthy, injected-fault repair and retest phases for 64-by-8 single-port and 512-by-32 dual-port SRAM models. These simulations use generated SRAM models. The physical macro MBIST gate remains open. Coverage-instrumented vector and RMSNorm tests were retried with an aligned Python environment after the first compile failed with an SRE module mismatch. See `build/dft_pt2` and `build/coverage_pt2_norm_retry.log`.
- **C1/B5/D5.** Real Yosys-Slang/ABC synthesis is now selectable through the aggregate flow, with an explicit analytical mode. Eight real SKY130 trials on `e2m1_mul` reported best delay 2,136.57 ps. The fresh benchmark manifest verifies all 24 pairs (2 measured, 22 unhardened). A freshly generated 85-row local scorecard passed verification. The focused tool batch had 54 passes and two benchmark assertions failed on the live vector ECO's 252 DRC markers. The checked-in report and commercial ADP and full-design ICG measurements remain open.
- **C4/D2.** A timed matched GF180 `e2m1_mul` full-flow replay precedes its paired ECO measurement in `build/roadmap_part2_c4`. The 10% turnaround target and bounded real post-route Pareto search remain open. Provisional D2 edits are unstaged. Their successful-live-trial regression exposed a dimensionality error in the untracked hypervolume implementation.

### Continuation measurements

- **B4.** All three coverage-instrumented simulations passed. Merged vector-adder and RMSNorm coverage reached 453/468 lines (96.79%), 246/297 branches (82.83%), and 2,370/2,542 toggles (93.23%). The 95% raw toggle gate remains open. Source inspection found 132 uncovered directions across three carry-through signals for special-value mantissa bits 21:0. The RTL emits canonical NaN, infinity or signed zero on that path, so these bits remain zero after reset. They are still counted in the raw total. See `build/coverage_pt2_norm/coverage_summary.json`.
- **C4.** The matched GF180 `e2m1_mul_asic` full run took 967.28 s and the ECO took 120.198 s (12.43% of full runtime). The ECO removed four slew violations. Worst setup improved from -1.4201 to -1.4030 ns and remains negative. The under-10% turnaround gate remains open. See `build/roadmap_part2_c4/eco/e2m1_mul_asic.eco.json`.
- **A5/C2/C3.** The server restart interrupted RMSNorm during detailed routing and interrupted the 16-bank GF180 CTS retry. RMSNorm routing was relaunched from its pre-DRT checkpoint. The SRAM PDN probe emitted final views for the probe stage. The probe verified connected VDD and VSS shapes using Metal2/Metal3-to-Metal4 macro bridges. A one-thread recovery continued from that checkpoint with corrected CTS legalization displacement. Full cluster physical signoff remains open.
- **B2.** Both fast- and slow-corner vector SDF runs passed two tests each with zero timing and non-diode annotation errors. The full matrix remains open. X-prop now inherits synthesis parameter overrides from the routed configuration. The focused SDF, benchmark and autotune batch passed 66 tests in the working tree.

### Recovered signoff results

- **A5 RMSNorm.** The early-select route finished. At 50 MHz, worst setup was -1.435 ns versus -1.759 ns for the matched baseline, with 308 setup, 237 slew and 13 capacitance violations. Worst hold was +0.167 ns. Router, Magic and KLayout DRC, LVS, XOR and antenna were zero. The improvement in setup came with more slew violations, and the candidate remains isolated. See `build/rms_early_select/runs/rms_early_select_a5_route_recovery/final/metrics.json`.
- **C2/C3 SRAM.** The sixteen-bank GF180D cluster finished with zero global-routing overflow, router DRC and antenna violations. Worst setup and hold were +52.695 ns and +1.669 ns. Physical signoff failed with 416 Via3 XOR differences from overlapping via arrays, 40,092 Magic DRC markers inside SRAM boundaries, and four LVS errors involving supply connectivity. KLayout DRC lacked a configured runset. See `build/c2_sram16/runs/c2_gf180_sram16_signoff_recovery/final/metrics.json`.
- **B1/B2 and B4.** Vector X-prop passed four tests using the routed two-stage parameters. Routed EQY proved the vector handshake partitions and timed out on the data output at 420 seconds. Yosys SAT proved the low 22 bits of the combinational vector special-value signal constant zero. The raw toggle total retains all instrumented points.
- **D2/D5.** The dimensionality fix and provisional live-trial provenance changes passed the focused working-tree suite. They remain uncommitted along with the existing untracked hypervolume module. The regenerated scorecard verifies and reports the maximum available router, Magic or KLayout DRC count plus the measured ECO turnaround gate failure.

### Continued implementation

- **D2.** A single real GF180 LibreLane optimizer trial completed in 739.24 s. Setup slack improved from -1.6015 to -0.827 ns, with zero reported slew and router DRC violations. This is one measured trial and setup remains failing. KLayout DRC was unavailable. The generated trial report incorrectly labels 92.3617 MHz as GHz. The conversion was corrected to 0.0924 GHz in the working tree and covered by regression; regenerate reports before using that field. Optimizer changes and the pre-existing untracked `tools/neon_abo.py` remain uncommitted.
- **B1/B2.** Fresh routed EQY attempts for SDRAM, vector add, KV cache and top-4 routing exhausted their time budgets. RMSNorm SDF ff and ss each timed out at 390 seconds without completed tests. Timeout cleanup now stops detached EQY solver groups, and SDF annotation filtering requires matching diode arc evidence. The SDF and optimizer regression batch passed 56 tests.
- **A5.** A new reroute with 0.48 square-micron router-side metal-3 area margin reached zero router DRC and zero antenna violations. Extracted worst setup and hold are +1.09977 ns and +0.17508 ns. Seven max-RC slow-corner slew violations remain, with worst transition 0.75181 ns. Physical signoff is in `asic/vec_add_fp32/runs/vec_a5_next_signoff`.
- **C2/C3.** The 16-bank cluster rerouted using a Metal3-only macro power bridge. Power-grid connectivity, router DRC, antenna and GDS XOR checks passed, reducing XOR differences from 416 to zero. Magic DRC and LVS are in `build/c2_sram16/runs/c2_pdn_m3_signoff`. The GF180 KLayout DRC deck remains unavailable.

### Latest physical and optimizer results

- **C2/C3.** The Metal3-only 16-bank GF180 SRAM cluster passed GDS XOR, LVS, router DRC and antenna checks. Worst setup and hold were +50.137 ns and +1.247 ns. Magic DRC reported 38,100 markers, and timing checks reported 517 slew, 40 capacitance and 20 fanout violations. The GF180 KLayout DRC runset was unavailable. A standalone native 64-by-8 SRAM GDS checked with the same Magic technology reported 1,029 errors. The standalone and cluster results require rule-by-rule comparison before attributing all markers. See `build/c2_sram16/standalone_drc2.log` and `build/c2_sram16/runs/c2_pdn_m3_signoff/final/metrics.json`.
- **A5.** The 0.48-square-micron metal-3 route completed physical checks with seven slew violations, 213 Magic DRC markers, 49 KLayout DRC errors and six XOR differences. LVS and antenna passed. Worst setup and hold were +1.090 ns and +0.175 ns. See `asic/vec_add_fp32/runs/vec_a5_next_signoff/final/metrics.json`.
- **D2.** Commit `90c5855` includes the live-trial provenance and timeout changes, GHz conversion correction, and hypervolume fix. The focused regression passed 26 tests. The historical trial report retains the prior incorrect GHz field; the measured setup slack is -0.827 ns, giving 0.0924 GHz under the corrected calculation.

## 10. Curated Open-Source Tools & Verified Research References (Part 2)

- **Native Core Engines (Maximize First):**
  - **LibreLane 3.0.17** (`USE_SLANG`, METRICS2.1 `final/metrics.json`, 9-corner MCMM, `state_out.json` checkpointing)
  - **OpenROAD** (`mpl2` / Hier-RTLMP macro placer, `repair_timing` + `CTS_USEFUL_SKEW`, `PDNSim` `check_power_grid`/`analyze_power_grid`, `OpenRCX` coupled extraction, `write_abstract_lef`, OpenDB Python API)
  - **OpenSTA** (`read_vcd`, `read_saif`, `write_sdf`, `write_timing_model`, `check_timing`, `sta_pocv_mode` POCV/LVF, `report_aggressors` SI crosstalk)
- **Frontend, Lint, Synthesis & Datapath:**
  - `yosys-slang` & `pyslang` (IEEE 1800-2023 SystemVerilog AST & synthesis frontend; ETH Zurich PULP VLSI 2025 benchmarks)
  - **EPFL Mockturtle** (MIG/XAG Boolean networks) & **PruneX** (fast ABC `resub`/`mfs2` pruning)
  - **ROVER** (Coward et al., CAV 2023 — verified e-graph RTL datapath optimization), **E-Syn** (technology-aware e-graph extraction), and **Dr. RTL** (`arXiv:2611.13713` — autonomous RTL/synthesis optimization benchmarks)
  - **Timing-Driven Logic Remapping with Local Physical Context** (Jiang et al., `arXiv:2610.01918`, Oct 2026)
- **Placement & Routing:**
  - **AutoDMP** (`NVlabs/AutoDMP`, ISPD 2023) & **DREAMPlace 4.0**
  - **WireMask-BBO** & **IncreMacro / Hier-RTLMP / DG-RePlAce** (ICLR 2026 macro placement benchmarks)
  - **CUGR 2.0 / EDGE** (DAG-based 3D global routing)
- **Verification, Formal LEC, DFT & Debug UI:**
  - **`kepler-formal`** (KeplerTech open-source C++ multi-threaded LEC/SEC) & **Yosys EQY**
  - **GEM** (NVIDIA Research, DAC 2025 / `arXiv:2601.18140` — CUDA GPU cycle-exact RTL simulator)
  - **AUCOHL Fault** (Apache-2.0 scan-stitching architecture; pair with clean-license **CaDiCaL / Kissat** SAT-ATPG) & **AutoMBIST** (open-source MBIST/BIRA/BISR generator for SRAM macros)
  - **Naja / `naja-schematic`** (open-source netlist DB & lazy interactive schematic viewer)
- **Autonomous DSE & ML-for-EDA:**
  - **ORFS-agent** (`arXiv:2506.08332` — LLM + METRICS2.1 + BO closed-loop flow optimization)
  - **CircuitNet 3.0** (ICLR 2026 — multi-modal RTL-to-layout PPA dataset) & **CircuitOps** (`NVlabs/CircuitOps`) & **MasterRTL** (pre-synthesis RTL slack annotation)

---

## 11. Execution Record — Phase A2–A4 (2026-12-16 UTC)

All commands were run in WSL Ubuntu-24.04 after `source env.sh`. A1 was executed separately by Codex on `codex/asap7-phase-a1`; A5 (SKY130 timing/slew closure) remained under its existing claim and was not touched here.

**A2 — `USE_SLANG` rollout (done)**
- `asic/*/config.json` (13/13) now set `"USE_SLANG": true`.
- `neon_mxdot/syn/synth.tcl` probes `yosys -m slang` and uses `read_slang --top tt_um_neon_mxdot -G ROWS=$rows` when available, else falls back to `read_verilog -sv` + `hierarchy -chparam`.
- LibreLane 3.0.17 smoke test: 80/80 stages passed. Real `e2m1_mul` runs completed with the slang frontend (`Build succeeded: 0 errors, 0 warnings`) on `sky130A` and baseline-matched `gf180mcuD`.
- Measured on `e2m1_mul` gf180mcuD vs committed baseline `asic/e2m1_mul/runs/latest/final/metrics.json`: **0 PPA delta** on instances (505), area (8330.78 µm²), timing, DRV, wirelength, power, DRC/LVS. Synthesis step runtime **36.563 s → 4.261 s** (~8.6×), peak RSS 85 → 93 MiB. Total step runtime sum 627.6 s → 208.7 s (treat with caution: cache/threading differences).
- `neon_mxdot/syn/synth.tcl` ROWS=4 on SKY130 tt lib: slang 51,176.58 µm² vs `read_verilog -sv` 50,743.67 µm² (**+0.85%**), rc=0 both.
- Limitation: ASAP7 `bench_asap7.sh` / `bench_grid.sh` `read_slang` switch belongs to A1-owned files and was not modified here.

**A3 — Unified signoff cockpit (done)**
- New `tools/neon_signoff.py`: METRICS2.1 validator/normalizer, 14-gate scorecard (PASS/FAIL/SKIPPED/MISSING; overall PASS/FAIL/INCOMPLETE), `measurement_kind` on every record, `signoff_scorecard.json` + offline `signoff_report.html`, CLI exit 1 on FAIL / 2 on malformed input.
- Integrated: `tools/neon_flow.py` always emits the scorecard/report and `signoff_summary` (pre-route scorecards are `pre_route_estimate` and gate-MISSING by design); `tools/neon_pnr_report.py` renders the 14-gate scorecard when given `--scorecard` / bundle scorecard.
- Tests: `python3 -m pytest model/test_neon_signoff.py model/test_neon_flow.py model/test_neon_pnr_report.py model/test_neon_lint_cdc.py -q` → **51 passed**. Full `model/` suite → **312 passed, 2 skipped** (2 pre-existing collection errors in `test_softmax.py` / `test_swiglu_rmsnorm.py` from missing `numpy`).
- Real run `asic/e2m1_mul/runs/latest/final/metrics.json --run-dir asic/e2m1_mul/runs/latest`: **FAIL** — PASS=5, FAIL=2, MISSING=7. Gate 7 setup slack −1.6015 ns (`ss_125C_4v50`, 7 setup vio); Gate 8 `max_slew_violations=10`; gates 1,3,11,12,13 pass; gates 2,4,5,6,9,10,14 MISSING without extra evidence. With `--cdc-rtl rtl/common/async_fifo.sv` gate 2 flips to PASS (0 crossings); an injected unsynchronized CDC test file flips it to FAIL (1 crossing).
- Real run `asic/rmsnorm_lut/runs/v1_sky130/final/metrics.json`: **FAIL** — PASS=4, FAIL=2, MISSING=8; setup slack −2.5468 ns (115 vio), max-slew 1781, max-fanout 493. (This is the older `v1_sky130` run, not the newer `setup50_slew25` config.)

**A4 — Static lint / CDC / RDC engine (done; wired into `make lint` and CI)**
- New `tools/neon_lint_cdc.py` built on `pyslang` 12.2.0 elaborated AST: clock/reset/dataflow graph, detects unsynchronized CDC, RDC, mixed async/sync reset styles, inferred latches, width mismatches, dead modules; JSON output with `measurement_kind: "static_analysis"`, non-zero exit on errors.
- Tests: `python3 -m pytest model/test_neon_lint_cdc.py -q` → **9 passed** (unsynchronized CDC caught, 2-FF synchronized crossing not flagged, RDC, latch, width mismatch, dead module, clean design, CLI).
- Real RTL: `async_fifo` → 0 findings; `gpt_oss_soc` → 30 dead-module warnings, 0 CDC/RDC/latch/width (46 instances, 1140 signals); `neongrid_fabric` → 22 dead-module warnings, 0 CDC/RDC/latch/width (18,615 instances; analysis scope `module_representative`, 23 analyzed — limitation for repeated-instance cross-hierarchy paths). No unsynchronized CDC/RDC bugs found in the explored tops.
- CI wiring: `Makefile` adds `lint-cdc` (1.5 s `async_fifo` + 5.9 s `gpt_oss_soc`) as a prerequisite of `lint` (so `make all` runs it); full cluster top is opt-in `lint-cdc-grid` (~193 s, not in `make all`). `.github/workflows/ci.yml` installs `pyslang` into the OSS CAD Suite Python when missing, alongside numpy.
- Limitation: dead-module warnings are relative to the chosen top. Full `neongrid_fabric` CDC scan is too slow (~193 s) for default `make lint`, so it stays opt-in.

---

## 12. Execution Record — Phase B2–B5 (2026-12-16 UTC)

All commands were run in WSL Ubuntu-24.04 (`source env.sh` for OSS CAD Suite / Verilator / pytest; `asic/librelane.sh` for OpenSTA 2.7.0 / OpenROAD; `~/tools/mxdot-venv/bin/python` for `run_routed_gls.sh`). B1 (`tools/neon_lec.py`) remained under Codex `codex/phase-b1` claim and was not touched.

**B2 — SDF timing-annotated GLS & X-prop (done)**
- New `tools/neon_sdf_gls.py` + upgraded `tools/run_routed_gls.sh` (v2) + `model/test_neon_sdf_gls.py` (**26 passed**).
- Generates min (`ff`) and max (`ss`) `.sdf` via real OpenSTA `write_sdf`, adapts SKY130 9-arg timing checks to 5-arg for Icarus `-gspecify`, clamps negative SDF timingcheck limits conservatively to `0.000 ns`, runs `$sdf_annotate` routed GLS and Verilator `--x-initial unique --x-assign unique` X-prop, emitting Gate 10 JSON (`measurement_kind: "post_route_extracted"` / `"rtl_xprop"`).
- Real hardware runs:
  - `vec_add_fp32` (`asic/vec_add_fp32/runs/pipe2_slew45`): `ff` SDF (1.40 MB, 2,627 cells, 8,356 interconnects) + `ss` SDF (1.40 MB) both **PASS** (2/2 bit-exact, 0 timing violations); Verilator X-prop seeds 1 & 2 **PASS** (4/4, 0 X-prop failures).
  - `rmsnorm_lut` (`asic/rmsnorm_lut/runs/v1_sky130`): `ff` SDF (4.04 MB) + `ss` SDF (4.04 MB) emitted via OpenSTA; Verilator X-prop seeds 1 & 2 **PASS** (4/4, 0 X-prop failures).

**B3 — Vector-driven power, SI crosstalk & PDNSim IR drop (done)**
- Upgraded `tools/neon_vcd_power.py` (v2: fixed `get_nets -quiet` mapping, tagged analytical fallback `measurement_kind="analytical_proxy"` / `model_kind="analytical_vcd_proxy"`, added native OpenSTA `read_vcd`/`read_saif` `--opensta` backend returning `measurement_kind="post_route_extracted"`).
- New `tools/neon_mcmm.py` (PVT×RC×mode OpenSTA runner, `check_setup -verbose` SDC hard-gate, OCV/POCV derates, OpenRCX coupled-cap SI crosstalk) and `tools/neon_power_signoff.py` (`VCD -> OpenSTA -> OpenROAD PDNSim -> 2D thermal` closed loop, `< 3% VDD` IR gate, `< 0.5 °C` convergence).
- Tests: `model/test_neon_vcd_power.py`, `model/test_neon_mcmm.py`, `model/test_neon_flow.py` (**18 passed**).
- Real routed `tt_um_neon_mxdot` (`asic/neon_mxdot/runs/m5_9corner_d4/final`): OpenSTA `read_vcd` = **3.504865 mW** (internal 2.678 mW, switching 0.827 mW, leakage 0.070 µW); 3-corner MCMM+OCV **PASS** (worst setup `+0.24 ns` at `max_ss_100C_1v60`, worst hold `+0.15 ns` at `max_ff_n40C_1v95`); OpenRCX extracted **7,281 nets / 145,582 coupling caps** (worst victim `_01923_` Miller Δdelay `266.56 ps`); PDNSim `VPWR` @ 1.8 V **PASS** (`240.0 µV` worst IR drop = **0.01% VDD**); thermal converged `T_peak = 35.0 °C`.
- Limitations noted: LibreLane OpenSTA uses `check_setup -verbose` (not `check_timing`), lacks native `report_aggressors` (flagged `opensta_native_si_supported=false`, OpenRCX coupled-SPEF Miller model used), and SKY130/GF180 libs lack LVF `ocv_sigma_*` tables (calibrated OCV derates used).

**B4 — Coverage closure pipeline (done)**
- Upgraded `tb/grid_sim.py` (`COVERAGE=1` Verilator `--coverage-line --coverage-toggle --coverage-user`, distinct cache keys, per-run `.dat` collection to `NEON_COVERAGE_DIR`), created `tools/neon_verif.py` (`verilator_coverage` merge + LCOV/Verilator parser + hole reporting + threshold gates, `measurement_kind="rtl_coverage"`), upgraded `tools/sim_report.{py,html}` (`--coverage` offline HTML heatmaps & hole tables).
- Tests: `model/test_neon_verif.py`, `tb/test_grid_cache.py`, `tools/tests/test_sim_report.py` (**42 passed**).
- Real `COVERAGE=1` run on `tb/test_e2m1_mul.py` + `tb/test_sync_fifo.py`: Line **100.00%** (47/47), Branch **100.00%** (6/6), Toggle **99.34%** (300/302; `sync_fifo` 100%, `e2m1_mul` 98.44% with 2 real toggle holes detected).

**B5 — Fixed commercial-benchmark regression suite (done)**
- New `tools/neon_bench_suite.py` + `model/test_neon_bench_suite.py` (**12 passed**) + `docs/benchmark-suite.json`.
- Locks 6 designs (`mxdot_fma`, `vec_add_fp32`, `sdram_ctrl`, `weight_dma_burst`, `gpt_oss_top`, `mxdot_gemm_tile`) × 4 PDKs (`sky130A`, `gf180mcuD`, `ihp-sg13g2`, `asap7`) = 24 pairs with strict `DESIGN_NAME` matching and honest `unhardened` tracking (2/24 measured: `vec_add_fp32@sky130A` 52.53 MHz / 52,323 µm² / 2.39 mW, `sdram_ctrl@sky130A` 90.47 MHz / 41,278 µm² / 2.08 mW; 22/24 honestly `unhardened`).
- Combined Phase B2–B5 verification suite: **94 passed** (`model/test_neon_{sdf_gls,vcd_power,mcmm,verif,bench_suite}.py tb/test_grid_cache.py tools/tests/test_sim_report.py`).

---

## 13. Execution Record — Phase C1–C4 (2026-12-16 UTC)

All commands were run in WSL Ubuntu-24.04 (`source env.sh`; OpenROAD/OpenSTA via `asic/librelane.sh`). Combined Phase C verification suite: **83 passed** (`model/test_neon_{synth_opt,clock_gate,datapath_opt,openroad_tile,hier_pnr,floorplan,eco,route_eval,flow}.py`).

**C1 — Real synthesis optimizer, ICG clock gating & e-graph datapaths (done)**
- `tools/neon_synth_opt.py` (v2): real Yosys (`read_slang` primary, `read_verilog -sv` fallback) + ABC SCL mapping + retiming (`abc -dff`) + Optuna/UCB1 bandit (`measurement_kind="post_synth_extracted"`; surrogate strictly `"analytical_proxy"`). Real SKY130 runs: `e2m1_mul` best delay `2136.57 ps` / area `590.57 µm²` (99 cells); `sync_fifo` (`--retime`) 5 Pareto points (`1599.64 ps` / `2934.06 µm²`).
- `tools/neon_clock_gate.py`: automated PDK ICG (`sky130_fd_sc_hd__dlclkp_1`) insertion for `>= 8`-bit enabled FF banks + Yosys `clk2fflogic`/`equiv_induct` formal LEC. `vec_add_fp32` (`PIPE_STAGES=2`): `104/106` FFs gated (`98.11%`), area `10861.67 → 10033.37 µm²` (`-828.29 µm²`), LEC **PASS** (`1054` proven). `sync_fifo`: `128/138` FFs gated (`92.75%`), area `5225.01 → 4083.92 µm²`, LEC **PASS**.
- `tools/neon_datapath_opt.py`: equality-saturation e-graph rewriter (`egglog` optional, pure-Python union-find e-graph default) + Yosys formal LEC (`equiv_make`/`sat -verify`) + Liberty synthesis check. `a*12 + b*12 + c` → `csa3(((a+b)<<3), ((a+b)<<2), c)`: LEC **PASS_SAT** (`16/16` bits), SKY130 area `1614.05 → 1278.73 µm²` (`-20.78%`).

**C2 — Hierarchical macro hardening & tile PnR (done)**
- Upgraded `tools/neon_openroad_tile.py` (v2) with PDN, pre/post-CTS/post-GRT `repair_timing`, OpenRCX, `write_abstract_lef`, `write_timing_model`, and METRICS2.1 `metrics.json`.
- Created `tools/neon_hier_pnr.py` (Stage 1 leaf macro hardening + Stage 2 parent cluster assembly & cross-macro STA read-back).
- Live OpenROAD SKY130 run (`e2m1_mul_asic`, 10 ns clock): die `78.64 × 78.64 µm`, `0` DRC, setup `+5.630 ns`, hold `+0.721 ns`, emitted `e2m1_mul_asic.lef` (5.5 KB, 27 pins) + `e2m1_mul_asic.lib` (20.0 KB, 38 timing arcs); 2× macro parent cluster read-back verified cross-macro path (`+8.329 ns` setup, `+0.489 ns` hold, `0` overlaps).

**C3 — Pluggable macro placement hub (done)**
- Upgraded `tools/neon_floorplan.py` (v2) with `BACKEND_REGISTRY` (`ring`, `wiremask_bbo` + IncreMacro, `mpl2` OpenROAD `rtl_macro_placer`, `autodmp` Bookshelf/config adapter), RUDY congestion evaluator, and `benchmark` CLI.
- ASAP7 cluster benchmark (`analytical_proxy`): 16-macro HPWL `14,675 → 7,896 µm` (`-46.19%`), RUDY overflow `-52.03%`; 32-macro HPWL `49,349 → 24,893 µm` (`-49.56%`), RUDY overflow `-59.57%`; `0` overlaps. `mpl2` probed live OpenROAD; `autodmp` honestly reported `unavailable`.

**C4 — Incremental `.odb` ECO, local remapping & router benchmark (done)**
- Created `tools/neon_eco.py` (`drv`, `timing`, `leakage`, `local_remap`, `all` modes via OpenROAD/OpenDB) and `tools/neon_route_eval.py` (FastRoute vs CUGR 2.0).
- Live post-route `.odb` ECO on `e2m1_mul_asic` (`gf180mcuD`, `ss`, `mode=all`): max-slew `4 → 0`, setup WNS `-1.4201 → -1.4030 ns`, TNS `-5.5525 → -5.3615 ns`, hold WNS `+1.2976 → +1.3343 ns`, leakage `-41.565%`, `0` DRC, `46.32 s`.
- Live FastRoute benchmarks (`pre_route_estimate`): `e2m1_mul_asic` (`7022 µm`, `1038` vias, `0` overflow, `10.74 s`), `sdram_ctrl` (`79,557 µm`, `14,602` vias, `0` overflow, `18.17 s`); `cugr2` honestly `unavailable`.

---

## 14. Execution Record — Phase D1–D5 (2026-12-16 UTC)

Combined Phase D verification suite on top of the B/C suites: **108 passed** (`model/test_neon_{predict,circuit_graph,workbench,scorecard}.py tb/test_grid_cache.py model/test_neon_verif.py`), plus per-track suites (D1 34, D2 21+7, D5 32). D1 and D2 were independently re-verified in-parent before commit.

**D1 — Commercial-clean DFT & SRAM MBIST (done)**
- `tools/neon_dft.py` (2,908 lines) + `model/test_neon_dft.py` (**34 passed**): Yosys-gate JSON -> scan-FF substitution + balanced multi-clock chains with negedge lockup latches + SDC/STIL; pure-Python CDCL SAT-ATPG with 64-way fault sim + greedy compaction (`cadical`/`kissat` auto-detected, absent here); AutoMBIST March-C- + BIRA/BISR.
- Real: `e2m1_mul` 334/334 stuck-at (100%), TDF 128/128 in 12 compacted vectors; `sync_fifo` 2 chains (39/38), 582 fault sites -> 100% stuck-at, 18 vectors. MBIST 256x64 sim (Icarus): healthy PASS -> injected stuck-at @addr128/bit0 DETECTED -> 1 spare row BISR repair -> retest PASS.

**D2 — Autonomous closed-loop PPA optimizer (done)**
- `tools/neon_autotune.py` (new, ORFS-agent-style `diagnose`/`optimize`/`report`) + `neon_study.py` v2 (NSGA-II, hypervolume, early pruning) + `neon_overnight.py` v2 (budget/resume JSONL) + **21 + 7** tests.
- Real `diagnose` over `vec_add_fp32/vec_clean50`, `rmsnorm_lut/v1_sky130`, `sdram_ctrl/RUN_2026-12-10_17-07-29`, `e2m1_mul/latest`: emitted ranked knob targets (GRT_ADJUSTMENT 0.4, MAX_FANOUT_CONSTRAINT 8, GRT_RESIZER_SETUP_SLACK_MARGIN 0.45/0.35, SYNTH_STRATEGY DELAY 2 ...), `measurement_kind: post_route_extracted`.

**D3 — Real ML PPA surrogates & RTL slack annotation (done)**
- `tools/neon_circuit_graph.py` v2 (`export_odb_circuit_graph`, CircuitNet-3.0 tables) + `tools/neon_predict.py` (pure-Python GBM/ridge, honest LOO CV) + `annotate_rtl_slack`.
- Real: ODB graph from `e2m1_mul_asic.odb` = `post_route_extracted`; 5 surrogate checkpoints trained on 21 real METRICS2.1 runs (`ml_surrogate`, `pure_python_gbm`, cv_r2 0.72, cv_mae reported as-is).
- Parent-fixed a real parsing gap the agent's tests missed: Yosys 0.71 nests `src` under `attributes` and emits `line.col-line.col` ranges (was silently reporting 0 hotspots + `yosys_src_attributes_unavailable`); also filters `techmap.v` logic-library chunks out of RTL rankings. Now 12/12 hotspots on `vec_add_fp32.sv` (L277, L287, L106...), regression-tested.

**D4 — Interactive debug workbench & GPU sim hook (done)**
- `tools/neon_workbench.py` (75 KB) + `tb/grid_sim.py` GEM dispatch + **52** tests (workbench 31 + cache/verif 21).
- Real offline `build/workbench/e2m1_mul_workbench.html` (250,895 B, CSP `default-src 'none'`): 505 cells / 172 nets hierarchical SVG explorer, layout canvas 106.32 x 124.24 um with 6 badged layers (critical_path `post_route_extracted`, rudy `analytical_proxy`, ir_drop `post_route_extracted`, thermal `ml_surrogate`, signoff `post_route_extracted`, coverage `rtl_coverage`), 14-gate strip (MISSING never renders as PASS).
- GEM adapter (`SIM=gem`): `probe_gem_backend`/`build_gem_command`/manifest tagged `gpu_rtl_simulation`; absent GEM/CUDA -> structured `unavailable` / RuntimeError, never faked. Also fixed a real IR map bug: contradictory parametric supplies vs measured IR CSV silently zeroed the drop map (now falls back to the CSV domain, worst drop 0.000917 V = 0.018% matching `irdrop.rpt`).

**D5 — Reproducible commercial-reference scorecard (done)**
- `tools/neon_scorecard.py` (98 KB) + `docs/commercial-reference-scorecard.md` + **32** tests.
- 79 rows (28 neon_runs, 13 flow_comparison, 5 exit_criteria, 10 commercial_reference, 23 benchmark_coverage): 44 `neonsilicon_measured`, 6 `published_literature` (ETH PULP yosys-slang VLSI'25, AutoDMP ISPD'23, WireMask-BBO/IncreMacro ICLR'26, ROVER CAV'23, ORFS-agent arXiv:2506.08332, CircuitNet 3.0 ICLR'26), 27 `unavailable_no_commercial_license` (all values empty -- zero fabricated commercial numbers).
- `--verify` re-extracts every claimed value from disk + freshness check: `VERIFY PASS`, exit 0.
- Part 2 section 9 gate statuses on real data: `signoff_14gate_cockpit` **FAIL** (negative setup WNS live, e.g. `e2m1_mul:latest` -1.60 ns), `synthesis_adp_parity`/`hier_pnr_macro_abstraction`/`verification_coverage_dft` **PARTIAL**, `eco_turnaround_autotune` **UNVERIFIED** (ECO 46.32 s real but `full_pnr_wall_s` null -> honest, not guessed).
