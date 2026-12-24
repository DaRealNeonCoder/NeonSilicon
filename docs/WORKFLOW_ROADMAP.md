# neonSilicon engineering workflow

> **Agent instructions:** Follow [NEONSILICON_AGENT_PROMPT.md](NEONSILICON_AGENT_PROMPT.md) before starting work, and claim your task in the table below.

## Active Claims

| Item / Tool | Owned Files | Agent / Session | Status | Updated (UTC) |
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
| A5, B4 and D1 physical closeout and verification coverage | isolated A5 runs, coverage and DFT evidence, roadmaps | Codex coordinator | partial: two ATPG and two MBIST model checks complete; coverage and RMSNorm routing running | 2026-12-18 03:19 UTC |
| A5 RMSNorm early-select and vector ECO routed validation | `build/rms_early_select/`, vector ECO runs, roadmaps | Codex | partial: vector electrical closure demonstrated; physical gates open; RMSNorm rerun in progress | 2026-12-18 03:04 UTC |
| Part 2 A5 SKY130 signoff follow-up | `asic/vec_add_fp32/`, `docs/vec-add-sky130.md`; RMSNorm investigation; roadmaps | Codex A5 follow-up | partial — CTS run zero fanout/59 slew; RMSNorm setup and slew open; experiments recorded in Part 2 | 2026-12-17 |
| Part 2 Phase D1–D5: Commercial-clean DFT/MBIST, Autonomous PPA optimizer, ML surrogates/RTL slack, Debug workbench & GPU sim hook, Commercial-reference scorecard | `tools/neon_{dft,autotune,study,overnight,predict,circuit_graph,workbench,scorecard}.py`, `tb/grid_sim.py`, `model/test_neon_{dft,autotune,predict,circuit_graph,workbench,scorecard}.py`, `docs/commercial-reference-scorecard.md` | Hermes Phase D (5 subagents) | done — 108 pytest pass + real ATPG/MBIST/OpenDB/GBM/workbench/scorecard runs; B1 (LEC) still with Codex | 2026-12-16 21:55:00 |
| Part 2 Phase C1–C4: Synth opt/ICG/e-graph, Hierarchical tile PnR, Macro placement hub, Incremental `.odb` ECO & router eval | `tools/neon_{synth_opt,clock_gate,datapath_opt,hier_pnr,openroad_tile,floorplan,eco,route_eval}.py`, `model/test_neon_{synth_opt,clock_gate,datapath_opt,hier_pnr,openroad_tile,floorplan,eco,route_eval}.py` | Hermes Phase C (4 subagents) | done — 83 pytest pass + real Yosys/ABC/OpenROAD/OpenSTA runs | 2026-12-16 20:42:00 |
| Part 2 Phase B2–B5: SDF-GLS/X-prop, VCD-OpenSTA/MCMM/PDNSim, Coverage pipeline, Benchmark regression suite | `tools/run_routed_gls.sh`, `tools/neon_{sdf_gls,vcd_power,mcmm,power_signoff,verif,bench_suite}.py`, `tb/grid_sim.py`, `tools/sim_report.{py,html}`, `model/test_neon_{sdf_gls,vcd_power,mcmm,verif,bench_suite}.py`, `docs/benchmark-suite.json` | Hermes Phase B (4 subagents) | done — 94 pytest pass + real OpenSTA/OpenROAD/Verilator/Icarus runs | 2026-12-16 20:18:00 |
| B1 post-route LEC, initial EQY proof | tools/neon_lec.py, Makefile lec target, roadmap | Codex (codex/phase-b1) | in progress | 2026-12-16 18:26:21 |
| A1 ASAP7 multi-corner closure | tools/bench_asap7.sh, tools/bench_grid.sh, tools/route_grid.sh, tools/grid_*.tcl, tools/asap7*, roadmap and README | Codex (codex/asap7-phase-a1) | done (848157c, two-block replay verified) | 2026-12-16 13:27:00 |
| Part 2 Phase A2–A4: USE_SLANG rollout, signoff cockpit, lint/CDC engine (see WORKFLOW_ROADMAP_PT2.md §11) | asic/*/config.json, neon_mxdot/syn/synth.tcl, tools/neon_signoff.py, tools/neon_lint_cdc.py, model/test_neon_{signoff,lint_cdc}.py, tools/neon_flow.py, tools/neon_pnr_report.py | Hermes Phase A (3 subagents) | done; 51 targeted pytest + 312 model pytest pass (follow-up row below for ASAP7 slang + CI wiring) | 2026-12-16 13:56:00 |
| Part 2 A2 remainder: `read_slang` in ASAP7 scripts | tools/bench_asap7.sh, tools/bench_grid.sh, tools/grid_route.tcl, tools/grid_detailed_route.tcl, tools/asap7_openroad.tcl, tools/route_grid.sh | Hermes A2-ASAP7 (subagent) | done (ce88b01) — bench_grid mxdot_fma −8.9%, grid_acc +7.9% delay; dma_burst pinned to read_verilog | 2026-12-16 23:50:00 |
| Part 2 A4 remainder: lint/CDC wired into `make lint` + CI | Makefile, .github/workflows/ci.yml, docs/WORKFLOW_ROADMAP_PT2.md | Hermes A4-CI (subagent) | done (ce88b01) — `make lint` ~4 s, CI installs pyslang | 2026-12-16 23:50:00 |
| Part 2 A5: close SKY130 timing/slew/DRV violations (`rmsnorm_lut`, `vec_add_fp32`) | asic/{rmsnorm_lut,vec_add_fp32}/, rtl/norm/{rmsnorm_lut,vec_add_fp32}.sv, docs/rmsnorm-sky130.md, docs/vec-add-sky130.md | Hermes A5 (subagent + main) | partial — vec_add_fp32: 0 setup/0 hold all 9 corners, slew 48→61, fanout 117→1 (61 slew vio remain); rmsnorm_lut: setup −1.708 ns (was −2.547), slew 1781→175, fanout 0 (setup+175 slew/14 cap vio remain); DRC/LVS/antenna 0 both | 2026-12-16 23:50:00 |
| Commercial-EDA parity suite (synth_opt, vcd_power, chiplet, perfetto, circuit_graph, overnight) | tools/neon_{synth_opt,vcd_power,chiplet,perfetto,circuit_graph,overnight}.py, model/test_neon_{synth_opt,vcd_power,chiplet,perfetto,circuit_graph,overnight}.py, docs/WORKFLOW_ROADMAP.md | Antigravity EDA tools 5 | done (16/16 pytest) | 2026-12-15 21:45:15 |
| GF180 e2m1_mul ASIC & OpenROAD tile runner | tools/neon_openroad_tile.py, model/test_neon_openroad_tile.py, docs/plan.md, docs/WORKFLOW_ROADMAP.md | Antigravity Batch 3 | done | 2026-12-15 03:12:30 |
| Phase 0 primitives (sync_fifo + formal, async_fifo, uart) | rtl/common/{sync_fifo,async_fifo,uart_tx,uart_rx}.sv, formal/sync_fifo*, tb/test_{sync_fifo,async_fifo,uart}.py, docs/WORKFLOW_ROADMAP.md | Antigravity Batch 2 | done (e26f3aa) | 2026-12-15 02:26:45 |
| rmsnorm_scale_pipe formal, HBM+AXI integration, neonSim calibration | formal/rmsnorm_scale_pipe*, tb/grid_hbm_axi_tb.sv, tb/test_grid_hbm_axi.py, tools/neon_calibrate.py, model/test_neon_calibrate.py, docs/WORKFLOW_ROADMAP.md | Antigravity Batch 1 | done (c50c1fe) | 2026-12-15 02:20:00 |
| Unified ASIC flow orchestrator (neon_flow) | tools/neon_flow.py, model/test_neon_flow.py, docs/WORKFLOW_ROADMAP.md | Antigravity EDA tools 4 | done (4b96df1) | 2026-12-15 01:51:00 |
| GPT-OSS trace replay & OpenROAD auto-floorplanner | tools/neon_trace.py, model/test_neon_trace.py, tools/neon_floorplan.py, model/test_neon_floorplan.py, docs/WORKFLOW_ROADMAP.md | Antigravity EDA tools 3 | done (74962a0) | 2026-12-15 01:48:10 |
| Activity-based power/thermal & PnR bottleneck dashboard | tools/neon_power_thermal.py, model/test_neon_power_thermal.py, tools/neon_pnr_report.py, model/test_neon_pnr_report.py, docs/WORKFLOW_ROADMAP.md | Antigravity EDA tools 2 | done (fe77a28) | 2026-12-15 01:44:10 |
| SRAM macro LEF/Lib generator & cycle-level neonSim | tools/neon_sram_macro.py, model/test_neon_sram_macro.py, tools/neon_sim.py, model/test_neon_sim.py, docs/WORKFLOW_ROADMAP.md | Antigravity EDA tools | done (b351a5e) | 2026-12-15 01:35:00 |
| Grid AXI read & KV SRAM verification | formal/grid_axi_read*, formal/grid_kv_sram*, model/{test_,}grid_axi_read.py, model/{test_,}grid_kv_sram.py, tb/test_grid_axi_read.py, tb/test_grid_kv_sram.py, docs/plan.md, README.md, this claim | Antigravity HBM/KV | done (1829ba3) | 2026-12-15 01:06:00 |
| RMSNorm worst-corner timing | rtl/norm/rmsnorm_lut.sv, asic/rmsnorm_lut/, docs, this claim | Codex | routed improvement and GLS verified (a9f5e60), 50 MHz setup open | 2026-12-15 21:23:15 |
| SDRAM controller routed GLS | tb/test_sdram_ctrl.py, docs/sdram-ctrl-gls.md, this claim | Codex Luna | done (e32e116) | 2026-12-14 23:40:07 |
| vec_add_fp32 50 MHz SKY130 timing and routed GLS | asic/vec_add_fp32/, rtl/norm/vec_add_fp32.sv, formal/vec_add_fp32*, tb/test_vec_add_fp32.py, docs, this claim | Codex | 50 MHz setup, hold and GLS done (f265615), slew open | 2026-12-15 20:47:21 |
| Layer sequencer routed GLS | tb/test_layer_sequencer.py, docs/layer-sequencer-gls.md, this claim | Codex Luna | done (663dabe) | 2026-12-14 23:18:29 |
| Weight DMA routed GLS | tb/test_weight_dma.py, docs/weight-dma-gls.md, this claim | Codex Terra | done (cfd62f9) | 2026-12-14 23:25:03 |
| Grid HBM DMA verification | formal/grid_hbm_dma*, model/{test_,}grid_hbm_dma.py, tb/test_grid_hbm_dma.py, docs/plan.md, README.md, this claim | Antigravity HBM DMA | done (c715936) | 2026-12-14 22:56:00 |
| Include-aware builds and timing | build/sim-suite*, build/sim-report.html, docs/sim-cache.md, README.md, this claim | Codex continuation | done (c9b04c2, 2164646, c7cf2e7) | 2026-12-14 22:46:24 |
| Full simulation cache coverage | tb/grid_sim.py, tb/test_grid_cache.py, tb/test_{e2m1_mul,gpt_oss_*,grid_dma_sram,layer_sequencer,vec_add_fp32,weight_dma*}.py, tools/bench_sim_cache.py, Makefile, docs/sim-cache.md, this claim | Codex regression cache | done (6dd9819) | 2026-12-13 22:14:02 |
| Verilator cache and benchmark | tb/grid_sim.py, tb/test_grid_cache.py, tb/test_grid_multicast.py, tools/bench_sim_cache.py, Makefile, README.md, docs/sim-cache.md, this claim | Codex cache team | done (aaa6f69) | 2026-12-13 21:19:28 |
| Projection regression checks | tools/neon_compare.py, tools/grid_snapshot.py, model/test_neon_compare.py, .github/workflows/ci.yml, Makefile, README.md, docs/regressions.md, this claim | Codex regression team | done (fb59ce1) | 2026-12-13 20:25:24 |
| Resumable Optuna experiments | tools/frontier.html, tools/neon_study.py, tools/study_grid.py, model/test_neon_study.py, Makefile, README.md, docs/studies.md, this claim | Codex study team | done (5475fc3) | 2026-12-13 16:31:01 |
| neonExplore Pareto reports | tools/neon_frontier.py, tools/frontier.html, tools/requirements-frontier.txt, model/test_neon_frontier.py, Makefile, README.md, docs/frontier.md, docs/frontier-example.json, this claim | Codex tooling team | done (217921a) | 2026-12-13 16:14:25 |
| Grid SRAM DMA integration | formal/grid_dma_sram*, tb/grid_dma_sram_tb.sv, tb/test_grid_dma_sram.py, model/{test_,}grid_dma_sram.py, Makefile, README.md, docs/plan.md, this claim | Codex SRAM team | done (22254ad) | 2026-12-13 15:56:54 |
| Grid multicast verification | formal/grid_multicast*, model/{test_,}grid_multicast.py, tb/test_grid_multicast.py, Makefile, README.md, docs/plan.md, this claim | Codex multicast team | done (8ddf575) | 2026-12-13 15:46:41 |
| Burst DMA verification | rtl/mem/weight_dma_burst.sv, formal/weight_dma_burst*, model/{test_,}weight_dma_burst.py, tb/test_weight_dma_burst.py, Makefile, README.md, docs/plan.md, this claim | Codex DMA | done (5e8d9ad) | 2026-12-13 15:31:25 |

## Goal

The goal is to shorten the time from an architecture idea to a reproducible result for neonBolt and neonGrid. Start with the all-SRAM designs. Preserve separate measurements for single-stream latency and aggregate throughput at a fixed context and agent count.

## Ranked investments

| Rank | Investment | How we know it helps |
| --- | --- | --- |
| 1 | neonExplore with Optuna | Find designs that improve throughput within explicit area, power and cost limits. Retain the Pareto frontier. |
| 2 | Linux builds, persistent simulation cache and optional ccache | Measure cold and warm test times, disk use and rebuilds after RTL edits. |
| 3 | neonBench and CI | Compare two revisions with the same workload and flag correctness or throughput regressions. |
| 4 | OpenROAD flow scripts with ASAP7 | Route a tile and then a cluster. Report slack, congestion, area and critical paths. |
| 5 | Cycle-level neonSim | Explain idle cycles and quantify scaling losses from queues, multicast, KV banks and expert imbalance. |
| 6 | SRAM macros | Use compatible LEF and Liberty views, evaluating OpenRAM where supported. Check port counts, capacity, access time and energy. |
| 7 | High-memory Linux runner | Try a rental before buying. Measure peak RAM and job throughput with 64–128 GiB and local NVMe. |
| 8 | SymbiYosys and randomized verification | Prove KV isolation and request conservation. Exercise backpressure and reset. |
| 9 | Activity-based power and thermal analysis | Track energy per token, peak demand and sustained clock limits. |
| 10 | GPT-OSS-20B traces | Replay representative expert selections and KV access patterns from actual inference. |
| 11 | Architecture dashboard | Inspect bottlenecks and compare saved runs across revisions. |
| 12 | Commercial EDA and foundry access | Validate production timing, memory, power and layout when process access becomes available. |

## Implementation sequence

1. Speed up repeat builds. Keep simulation results isolated, test cache invalidation, bound storage, and include Grid elaboration and lint in CI. Keep a clean-build path.
2. Establish neonBench. Record revision, local changes, workload, clock, memory type, tool versions and per-stream and aggregate rates in machine-readable reports. Share configurations between models and RTL where supported.
3. Add neonExplore. Sweep legal tile counts, SIMD widths, banks, batches, bandwidth and scheduling parameters. Validate candidates against RTL before promoting them.
4. Add physical feedback. Floorplan SRAM banks and multicast wires alongside compute. Feed routed constraints into the model and label proxy technologies.
5. Build neonSim. Calibrate resource occupancy and stall counters against reduced RTL runs and recorded traces. Publish model error by workload.
6. Schedule bounded overnight searches. Archive seeds, results and failures. Recheck finalists using the regression suite and physical flow.

## Reporting rules

Keep analytical projections, RTL cycle counts, post-route timing and silicon measurements separate. Always publish context length, concurrency and assumed clock alongside tokens per second. Report unavailable area, cost and power as unknown. Never infer a full-chip clock from an isolated logic path.

## Available commands

Run from the repository root in Linux or WSL after `source env.sh`.

| Command | Coverage |
| --- | --- |
| `make grid-lint` | Elaborate the two SRAM and two HBM fabric configurations and lint the Grid blocks. Included in `make all` alongside pytest discovery. |
| `make neongrid-sram` | SRAM elaboration, lint, storage model and RTL tests. |
| `make grid-test` | Run the targeted tests without waiting for full-width lint during local iteration. |
| `make neongrid` | Grid lint and the targeted simulation suite. |
| `NEON_CACHE=0 python3 -m pytest -q tb/test_grid_sram.py` | Force a fresh SRAM simulation build without updating the cache. |
| `make benchmark` | Write analytical projections for six fixed profiles to `build/neonbench.json`. |

The SRAM, dispatcher and Grid integration tests retain up to 32 Verilator executables under `$XDG_CACHE_HOME/neonsilicon/v1` (default `~/.cache/neonsilicon/v1`). Keep this directory private and writable on Linux storage. The cache key covers ordered source paths and bytes, build options, tool identities and selected build variables. Verilator preprocessing tracks active includes. Unsupported options, unresolved dependencies and CI runs bypass reuse. Each invocation runs cocotb again in a fresh pytest directory. Force a rebuild after changing an underlying compiler or library in place.

### Grid SRAM DMA integration

Two readers share eight stripes on stack 1. Each simulator checked 36 shared
reads and 72 full-width transfers plus resets during an outstanding response
and a stalled final beat. The full suite passed 103 tests in 437.74 s.
The focused Icarus run passed six tests. See Phase 4 for reset assumptions.

ABC checked 14 frames with two credits per reader, 18-bit addresses and
bank 0's low byte. Bitwuzla reached seven covers by step 16. Eight-beat
completion is a witness beyond the safety bound. The integrated test has
no separate physical signoff. The synthesis and FPGA targets use e2m1_mul.

```bash
source env.sh
export PYTHONPATH="$HOME/.cache/neon-burst-pydeps:$PYTHONPATH"
make lint grid-lint synth fpga formal
verilator --lint-only -Wall -Wno-TIMESCALEMOD -Wno-SYNCASYNCNET --top-module grid_dma_sram_tb tb/grid_dma_sram_tb.sv rtl/mem/{weight_dma_burst,grid_multicast,grid_weight_sram}.sv
make test
PYTEST_ADDOPTS=-kgrid_dma_sram make test SIM=icarus
```

### Grid multicast verification

Two and four readers each issued 260 ordered reads per simulator plus directed
fault recovery. Bitwuzla proved both configurations and reached 10/10 covers.
The full regression passed 97 tests in 291.51 s and focused Icarus passed 7.
See Phase 4 for reset and producer obligations.

```bash
source env.sh
# Local NumPy installation for the OSS CAD Suite Python
export PYTHONPATH="$HOME/.cache/neon-burst-pydeps:$PYTHONPATH"
make lint grid-lint formal synth fpga
make test
PYTEST_ADDOPTS=-kgrid_multicast make test SIM=icarus
for c in 2 4; do
    yosys -p "read_verilog -sv rtl/mem/grid_multicast.sv; chparam -set C $c grid_multicast; synth -top grid_multicast; stat"
    yosys -p "read_verilog -sv rtl/mem/grid_multicast.sv; chparam -set C $c grid_multicast; synth_ecp5 -top grid_multicast -json build/mc-$c.json"
    nextpnr-ecp5 --85k --package CABGA381 --json build/mc-$c.json --out-of-context --freq 100 --report build/mc-$c-report.json
done
```

The ECP5 runs used 60 and 122 TRELLIS_COMB respectively and one FF each.
Neither reported a block clock limit. The default make synthesis and FPGA
targets measure e2m1_mul. No multicast ASIC signoff or routed GLS was run.

### Burst DMA verification

Run in WSL with NumPy available to the OSS CAD Suite Python. The full suite passed 90 tests in 560.17 s. The focused Icarus run passed 4 tests. Bitwuzla proved the default widths and reached 4/4 covers. See the Phase 4 reset and ordering assumptions in [plan.md](plan.md).

```bash
source env.sh
make lint formal
make test
PYTEST_ADDOPTS=-kweight_dma_burst make test SIM=icarus
make synth fpga
yosys -p 'read_verilog -sv rtl/mem/weight_dma_burst.sv; synth -top weight_dma_burst; abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; stat'
yosys -p 'read_verilog -sv rtl/mem/weight_dma_burst.sv; synth_ecp5 -top weight_dma_burst -json build/dma.json'
nextpnr-ecp5 --85k --package CABGA381 --json build/dma.json --out-of-context --freq 100 --report build/dma-report.json
```

The Make synthesis targets measure the multiplier. The direct DMA runs measured 12,513 generic cells and 123.4 MHz on ECP5 with 8,673 TRELLIS_COMB and 4,224 FF. This excludes board I/O and global clock routing. The FIFO used 4,096 data FF. Evaluate a synchronous RAM implementation and recheck stall behavior and latency before integration.

### Full regression build reuse

The include-aware run passed 157 tests per pass. Wall time was 581.363 s
cold and 105.317 s warm (5.52x), with 19 hits, zero bypasses and 16,562,048
retained bytes. The two Optuna modules skipped in the benchmark passed 37
tests in a separate environment. See the [benchmark details](sim-cache.md#include-aware-benchmark).

Run `make bench-sim-suite` with NumPy available. In this WSL working tree,
the two runs of `make test SIM=verilator` passed 141 tests each with two
optional modules skipped. Cold wall time was 1,054.704 s and warm wall time
was 296.895 s (3.55x). The warm run reused 15 binaries totaling 12,451,848
bytes and bypassed four builds containing the burst DMA formal include.
The separate Optuna environment passed all 37 study and frontier tests.
Existing local Grid runner changes were present during the benchmark.

### Measure repeat build speed

[Cache guide](sim-cache.md). On WSL with Verilator 5.055 devel and ccache
disabled, `make bench-sim-cache` measured the two-reader multicast test
at 20.143 s cold, 1.993 s warm and 16.236 s after editing temporary RTL.
The cache grew from 515,608 to 1,031,216 bytes after that edit. Both
reader counts together passed in 36.23 s cold and 4.67 s warm, with two
distinct keys. Eight cache tests and both Icarus tests passed.

### Run resumable grid studies

[Study guide](studies.md) covers setup, budgets and recovery. Run
`make study FRONTIER_PYTHON="$V" STUDY_PREFIX=build/grid-study STUDY_ARGS="--seeds 5 --trials 7"`
then repeat with 25 attempts. All 32 rows matched the fixed-page sweep.
Another invocation added no trials. At 2,048 context and 1.5 GHz assumed,
19 candidates remained across eight stream counts. The tooling suite passed
53 tests and an isolated checkout passed 37 study and frontier tests.
Next, compare histories across revisions using identical model inputs.

### Compare cost and throughput offline

See [frontier.md](frontier.md) for optional Optuna setup and a sample sweep.
`make frontier FRONTIER_PYTHON="$V" FRONTIER_INPUT=build/frontier-sweep.json`
writes self-contained HTML and annotated JSON. The five-seed run retained 19
of 32 rows across eight stream counts at 2,048 context and 1.5 GHz assumed.
All 36 frontier, benchmark and Grid model tests passed with Optuna 4.9.0.
Offline Chrome checks covered every point and the mobile layout. See the study guide for seeded grid searches.

### Check throughput regressions

Run `make regression` or [compare saved reports](regressions.md).
The eight-design baseline passed across five seeds per design. The 29
comparison tests passed in both the workspace and an isolated checkout.
The separate CI job checks projections only. Hardware tests remain independent.

### Compare projections

```bash
make benchmark BENCH_ARGS="--context 2048 --output build/before.json"
# After a performance model change
make benchmark BENCH_ARGS="--context 2048 --baseline build/before.json --output build/after.json"
```

The report records Git revision, dirty state, Python version and hashes of the benchmark and both models. The comparison checks profile names, context, concurrency, frequency, memory and KV format. Use 1–2048 tokens to fit 128 streams in 16,384 pages. A positive delta means higher projected aggregate throughput. RTL-only changes do not change the projection automatically.

The two Bolt profiles use streaming 16- and 64-lane vectors with BF16 KV. Grid uses 16 attention engines per cluster, paired I/O and INT8 KV across 128 or 256 tiles with 64 or 128 streams. Compare each profile against itself. The different KV formats matter when comparing designs.

### Explore SRAM configurations

```bash
make explore EXPLORE_ARGS="--dense --seeds 5 --min-tps 1000 --right-size-pages --elaborate"
make explore EXPLORE_ARGS="--streams 128 --seeds 5 --max-usd 5000 --rank tps_per_usd"
make explore-asap7 EXPLORE_ARGS="--streams 128 --seeds 5"
```

The first two commands write `build/explore.json`. Specify `--output PATH` to keep separate reports. The third writes `build/explore-asap7.json` and needs the three ASAP7 Liberty files used by `tools/bench_grid.sh`. Each report includes seed rates, assumptions and the winner's fabric parameters. Run `python3 tools/neon_explore.py --help` for the full set of limits.

- The default 32 configurations cover 128 and 256 tiles, 8 and 16 engines per cluster, and 16–128 streams in steps of 16. `--dense` checks all 192 balanced combinations. Fix `--streams` to compare hardware at the same concurrency.
- The ranking uses mean aggregate throughput across consecutive synthetic routing seeds starting at 87. Every seed must meet `--min-tps` averaged across streams. This does not guarantee individual latency. The default seed reproduces neonBench.
- The default 16,384 full-attention pages are shared across clusters. `--right-size-pages` changes the hardware configuration to the smallest supported power of two covering the requested context and streams. Each cluster retains its sliding rings. The report gives local `KV_PAGES`. `--elaborate` checks the selected parameters with slang. It does not run inference.
- `--max-area` limits total silicon across dies in mm². `--max-sram` uses decimal GB. `--max-usd` applies the [package assumptions](NEONGRID_SRAM.md) selected with `--scenario low|base|high`. Logic area is a fixed allowance per cluster, so engine count changes have no modeled area penalty.
- Power stays unknown unless supplied with `--pj-per-byte` for weight and KV traffic and `--other-watts` for all remaining power outside that traffic and useful projection MACs. The latter MACs use the N5 energy assumption in `perf_sim.py`. `--max-watts` filters the largest modeled seed average. Account for attention, unused lanes, interconnect, control and leakage in the overhead. This is a sensitivity model with no peak-current or thermal validation.
- Set `--ghz` to change the assumed clock. `make explore-asap7` maps the accumulator and FMA, then takes the reciprocal of the longer ABC delay. This tests clock sensitivity using unplaced blocks. Routing, SRAM access timing and system clock closure remain open.

### Route the accumulator and FMA

Run in Linux or WSL with the OSS CAD Suite and OpenROAD. The first physical-flow run
fetches 55 SHA-256-pinned [ASAP7 platform assets](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/b0352f38bfe3b3f6488e036a24ee76fe4c902a45/flow/platforms/asap7).
Set `OPENROAD` to an absolute executable path when it is outside PATH
and the Nix store. Four threads are used by default.

```bash
source env.sh
bash tools/bench_asap7.sh                  # RVT TT synthesis mapping
GLOBAL_ONLY=1 bash tools/route_grid.sh     # placement, CTS, and global-route estimates
bash tools/route_grid.sh                   # detailed route and extracted STA
STA_ONLY=1 bash tools/route_grid.sh        # re-read the routed ODB and SPEF
```

Yosys and ABC map to RVT TT with the SIMPLE, INVBUF, AO, and OA
combinational libraries and the SEQ library. OpenROAD loads RVT, LVT, and
SLVT cells across SS, TT, and FF, places tap and endcap cells, and builds
the ORFS M1/M2/M5/M6 power grid. The physical flow repairs setup before
CTS and after global routing, repairs hold, attempts native leakage
recovery, and checks the P/G connections. Set `ASAP7_SETUP_MARGIN_PS` to
request extra setup slack in ps. The installed OpenROAD
(`dcf36133`) runs standard CTS. The script requests native useful skew
on builds that expose the option. [Root-clock useful-skew fix](https://github.com/The-OpenROAD-Project/OpenROAD/pull/12736)

The runs write `build/route/<top>` or `build/global-route/<top>`.
The flow saves the global checkpoint before starting a fresh detailed-route
process. The detailed router and OpenRCX reload the physical checkpoint
without keeping the timing libraries resident. Each extracted run writes
the routed ODB, DEF, SPEF, router DRC and antenna reports, and a combined `metrics.json` with native METRICS2.1
stage keys. Independent STA at each Liberty corner uses the same
extracted RC model. The compatibility log `sta.log` contains the TT
readout. Stage and top-level `measurement_kind` values distinguish
estimates from extracted results.

Repeat runs map the netlists and check the cached route's hashes.
Use `FORCE_ROUTE=1` for a fresh route. Inspect `attempt.log` if routing
fails. STA-only mode reads the existing route artifacts.

The constraints remain a 2,400 ps clock, 100 ps input and output delays,
20 ps input transition, 2 fF output loads, and 35% starting utilization.
These are separate block layouts on the predictive ASAP7 PDK. The
router's DRC and the power connectivity check are open-flow diagnostics.
The pinned LEFs lack antenna rules, and the flow has one extraction
model for all three cell corners. The FF RVT SIMPLE Liberty has
conditional timing arcs that differ from TT. OpenROAD logged arc-matching
warnings during multi-corner optimization. Independent single-corner STA
loads that corner's Liberty directly.

#### Initial ASAP7 results

OpenROAD `dcf36133` with the pinned platform, four threads per block, Yosys/ABC mapping. All periods are in ps. Setup and hold slacks refer to the 2,400 ps constraint.

| Block | ABC delay | Global min period | Extracted min period | Setup slack | Hold slack | Router violations | Cell area µm² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| grid_acc | 2,374.26 | 2,143.11 | 1,941.11 | 458.894 | 13.210 | 0 | 659 |
| mxdot_fma | 2,122.67 | 1,632.46 | 1,496.79 | 903.207 | 20.622 | 0 | 528 |

The extraction reports showed 97 and 69 unannotated drivers respectively, all tie-low outputs or dummy clock loads, and zero partially annotated drivers. The initial Tcl sessions encountered an error after reporting timing when the script changed on disk. Reopening both databases and reading their SPEF files independently reproduced the results. The runner now snapshots the Tcl inputs.

For 256 tiles, 16 engines per cluster, 128 streams, context 2,048 and seed 87, the workload model gives 23,798 tok/s with the ABC delay, 26,365 with global routing estimates and 29,109 with extracted block timing. No RTL optimization occurred between these estimates. The block timing methods and physical implementations differ. The 1.5 GHz target would require a 667 ps period.

#### WSL recovery and useful-skew validation

The WSL kernel killed OpenROAD after the guest's 3.5 GiB of RAM and
1 GiB of swap were exhausted. A 4 GiB task-specific swap file at
`/var/tmp/neonsilicon-a1.swap` raised active guest swap to 5 GiB without
restarting WSL. It was activated for the running WSL session.

The validation run uses OpenROAD `26Q4-3996-g3fbf01d660` from the official
Ubuntu 24.04 image, with the OCI application layer verified by SHA-256
`005c4e375785ffab7678e826ff5751daad81f2819b8585662464d03f94e30ebb`.
The tool wrapper and benchmark artifacts are in the WSL-native
`~/.cache/neonsilicon/openroad-3fbf01d660` and
`~/.cache/neonsilicon/a1-useful-skew` directories. [Root-clock useful-skew fix](https://github.com/The-OpenROAD-Project/OpenROAD/pull/12736)

In the new build, `grid_acc` reached global route with setup slack of
+64.520 ps and hold slack of +3.375 ps at 2,400 ps. Both supplies passed
connectivity checks with zero unconnected pins. Native useful-skew CTS
ran and inserted zero delay buffers. These measurements precede RC extraction.

#### Phase A1 benchmark status

OpenROAD `26Q4-3996-g3fbf01d660` completed the `mxdot_fma` rerun after
matching fillers to all three implant types. TritonRoute reported zero
DRC violations and both supplies passed connectivity after filler placement.
The combined `build/route/mxdot_fma/metrics.json` records independent
SPEF-based timing with the original 2,400 ps constraints.

| Corner | Min period (ps) | Fmax (MHz) | Setup slack (ps) | Hold slack (ps) |
| --- | ---: | ---: | ---: | ---: |
| TT | 1,105.69 | 904.41 | +1,294.306 | +35.703 |
| SS | 1,660.48 | 602.23 | +739.516 | +7.398 |
| FF | 796.75 | 1,255.10 | +1,603.252 | +37.199 |

Extracted TT Fmax rose 35.4% from the Part 1 baseline of 668.09 MHz.
`grid_acc` reached 715.61 MHz at TT, a 38.9% increase from 515.17 MHz.
One site of horizontal padding on both sides, a 300 ps setup-repair
margin, and detailed-router seed 13 cleared the M1 spacing conflict.
The run kept the original 2,400 ps benchmark constraint. The unpadded
default and 300 ps trials had extracted TT Fmax of 643.57 and 710.15 MHz,
respectively. Each finished with one router DRC violation.

| `grid_acc` corner | Min period (ps) | Fmax (MHz) | Setup slack (ps) | Hold slack (ps) |
| --- | ---: | ---: | ---: | ---: |
| TT | 1,397.41 | 715.61 | +1,002.587 | +37.461 |
| SS | 2,060.36 | 485.35 | +339.637 | +8.993 |
| FF | 1,026.07 | 974.59 | +1,360.232 | +33.122 |

Both blocks passed TritonRoute DRC and VDD/VSS connectivity. Detailed
`grid_acc` used 35 LVT and 86 SLVT cells, and `mxdot_fma` used 34 LVT
and 26 SLVT cells. Native useful-skew CTS proposed clock shifts for
both blocks and rolled them back after they worsened hold total
negative slack. Both clock trees retained zero useful-skew delay
buffers. Before the follow-up repair, extracted slew violations were present in the SS corner
for `grid_acc` (55) and in each corner for `mxdot_fma` (40 per corner).
These predictive-PDK results use the pinned platform's single
interconnect extraction deck across all three cell corners. Independent
interconnect corners require characterized reference parasitics.
[Pinned ASAP7 extraction configuration](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/b0352f38bfe3b3f6488e036a24ee76fe4c902a45/flow/platforms/asap7/config.mk)

A clean replay of commit `848157c` with two threads and the recorded
OpenROAD build reproduced both routed databases byte for byte and
matched all six extracted timing reports. The route artifact checksums
and both zero-length router DRC reports passed verification.


All six designs in `bash tools/bench_asap7.sh` mapped successfully.
The two route targets also mapped with the same Yosys/ABC recipe on both
the interrupted runs and the WSL-native validation copy.

| Block | Part 1 ABC delay (ps) | A1 ABC delay (ps) | A1 measurement |
| --- | ---: | ---: | --- |
| `grid_acc` | 2,374.26 | 2,200.79 | RVT TT pre-route estimate |
| `mxdot_fma` | 2,122.67 | 1,604.55 | RVT TT pre-route estimate |

The first A1 route reached detailed routing for `grid_acc`. WSL's kernel
logged an out-of-memory kill during the concurrent regression run. The
runner now saves the global checkpoint and runs the detailed router
without the Liberty files resident. Subsequent runs at one and two
threads lost their WSL session, including a run from the Linux-native
filesystem. Those interrupted trials preceded the newer OpenROAD run reported above.

Verification passed for `make lint`, all 10 `make formal` jobs,
`python3 -m pytest -q neon_mxdot/tb/run_tests.py -k test_fma`, and
`SIM=icarus python3 -m pytest -q tb/test_grid_interfaces.py -k acc`.
After the WSL swap fix, the full Verilator `make test` run passed 321
tests with two skips in 933.26 s. It used the local NumPy cache documented
above. Independent TT STA of the Part 1
`grid_acc` ODB and SPEF reproduced its 1,941.11 ps minimum period.

#### Extracted slew closure

A post-global-route OpenROAD design repair, after hold buffering and
power recovery, uses 20% slew headroom before rerouting. It fixes the
`mxdot_fma` reset-branch slew and the two slow-corner `grid_acc` nets.
The run keeps the original 2,400 ps constraint and Liberty limits.

| Block | Extracted TT Fmax (MHz) | Worst setup (ps) | Worst hold (ps) | Slew violations SS/TT/FF | Router DRC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grid_acc` | 719.05 | +344.863 | +8.724 | 0/0/0 | 0 |
| `mxdot_fma` | 909.68 | +750.705 | +8.782 | 0/0/0 | 0 |

Both blocks also report zero max-capacitance violations across all three
cell corners and pass VDD/VSS connectivity. Extracted STA logs now list
the individual max-slew violations when they occur.

### Reference sweep

At 2,048 context and 1.5 GHz, seeds 87–91, the dense sweep selected 256 tiles and 16 engines per cluster for the highest aggregate rate meeting 1,000 tok/s per stream on average for each seed. The 64-stream configuration with 2,048 local pages passed slang elaboration. The base package model gives the following projections.

| Streams | Full pages per cluster | SRAM GB | Package USD | Aggregate tok/s | Mean tok/s per stream |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 4,096 | 18.027 | 4,641 | 65,452 | 1,023 |
| 64 | 2,048 | 16.416 | 4,275 | 65,452 | 1,023 |
| 128 | 4,096 | 18.027 | 4,641 | 84,945 | 664 |

Reducing the pool saves an estimated 1.61 GB and $366 per package at 64 streams. The smaller pool fits exactly 64 balanced streams at this context. Leave capacity for longer sequences if needed. The model assumes page capacity does not change clock or bandwidth.

---

## Open-source equivalents to commercial EDA (Rank #12)

To avoid depending on commercial EDA suites (Synopsys, Cadence, Siemens EDA, Ansys) during architectural and physical exploration, map each commercial capability to open-source tools we can adopt or build in sequence:

| Domain | Commercial Leaders | Open-Source Baseline / Repos | What to Build / Adopt Next |
| --- | --- | --- | --- |
| Architecture & DSE | Synopsys DSO.ai, Cadence Cerebrus | `tools/neon_explore.py`, Optuna, Timeloop | Multi-objective Optuna/Pareto `neonExplore` coupled to physical area/delay/power & `neonSim` |
| Cycle-accurate profiling | Synopsys Platform Architect, Cadence Perspec | `tools/grid_perf.py`, `SCALE-Sim` | Trace-driven `neonSim` replaying real `gpt-oss-20b` MoE/KV traces + Perfetto timelines |
| Synthesis & PnR (RTL→GDS) | Synopsys Fusion Compiler, Cadence Genus/Innovus, Siemens Aprisa | Yosys + ABC + OpenROAD (`OpenROAD-flow-scripts`, LibreLane), `NVlabs/AutoDMP` | ASAP7 OpenROAD + AutoDMP tile/cluster flow feeding real routed `Fmax` & congestion back to `neonBench` |
| STA, parasitics & power | Synopsys PrimeTime/PrimePower, Cadence Tempus/Voltus, StarRC | OpenSTA, OpenRCX | VCD → OpenSTA activity-based power flow measuring real `tok/s/W` from `gpt-oss-20b` toggle rates |
| SRAM memory compiler | Synopsys / Arm Artisan / TSMC Compilers | `VLSIDA/OpenRAM`, `bespoke-silicon-group/bsg_fakeram` | Parameterized ASAP7 SRAM macro generator (`FakeRAM` + CACTI/energy tables) for banked weight/KV/scratchpad memories |
| Multi-die / chiplet / thermal | Synopsys 3DIC Compiler, Cadence Integrity 3D-IC, Ansys RedHawk-SC | OpenROAD PDNSim, `uvahotspot/HotSpot` | Chiplet + thermal/power-density planner (`neon_cost.py` + `HotSpot` 2D/3D grid + UCIe latency model) |
| Verification & formal | Synopsys VCS/VC Formal, Cadence Xcelium/JasperGold, Siemens Questa | Verilator, Slang, cocotb, SymbiYosys (`tb/grid_sim.py`, `neonBench`) | Cached `neonBench` + SymbiYosys formal suite (KV isolation, DMA conservation, multicast lockstep) |
| ML-for-EDA infrastructure | Vendor internal ML platforms | `NVlabs/CircuitOps`, `CircuitNet` | Optional Python graph exporter from OpenROAD for fast ML surrogate prediction of congestion/timing |

### GPU/ML chip placement (when it helps)

- **DREAMPlace** ([`limbo018/DREAMPlace`](https://github.com/limbo018/DREAMPlace), Lin et al., DAC 2019) casts analytical VLSI global placement as PyTorch neural-network training on GPUs (`30×+` faster than CPU placers).
- **AutoDMP** ([`NVlabs/AutoDMP`](https://github.com/NVlabs/AutoDMP), Agnesina et al., ISPD 2023) extends DREAMPlace with multi-objective Bayesian optimization to simultaneously place **large SRAM macros + standard cells**, outputting OpenROAD-compatible `DEF` floorplans.
- **DG-RePlAce** (UCSD / OpenROAD) adds dataflow-driven GPU placement for regular 2D ML accelerator arrays.
- **Hier-RTLMP** (Kahng et al., ISPD 2022; built into OpenROAD `src/mpl`) provides a strong CPU hierarchical macro-placement baseline; **AlphaChip / Circuit Training** ([`google-research/circuit_training`](https://github.com/google-research/circuit_training), *Nature* 2021) uses RL for macro placement (heavier to run than AutoDMP).
- **Sequencing rule:** Placement tools optimize **routed `Fmax`, wirelength, and congestion** — not architectural cycle count. Adopt them *after* Step 4 (OpenROAD ASAP7 flow + `bsg_fakeram` / `OpenRAM` `.lef`/`.lib` macro views) is working.

### Curated open-source repositories & reference papers

**Open-source EDA, synthesis & ML-for-EDA:**
- **OpenROAD / ORFS:** [`The-OpenROAD-Project/OpenROAD`](https://github.com/The-OpenROAD-Project/OpenROAD), [`The-OpenROAD-Project/OpenROAD-flow-scripts`](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) (ASAP7 7nm FinFET flow, OpenSTA, OpenRCX, PDNSim)
- **SRAM macros:** [`VLSIDA/OpenRAM`](https://github.com/VLSIDA/OpenRAM), [`bespoke-silicon-group/bsg_fakeram`](https://github.com/bespoke-silicon-group/bsg_fakeram)
- **BOiLS** (*"Bayesian Optimisation for Logic Synthesis"*, Grosnit et al., DATE 2022; [`050-BOiLS`](https://github.com/SZU-AdvTech-2023/050-BOiLS-Bayesian-Optimisation-for-Logic-Synthesis)) — automated Bayesian search over Yosys/ABC optimization recipes for `Fmax` and area
- **TimingPredict** (*"A Timing Engine Inspired GNN Model for Pre-Routing Slack Prediction"*, Guo et al., DAC 2022; [`TimingPredict/TimingPredict`](https://github.com/TimingPredict/TimingPredict))
- **ChiPBench** (*"Benchmarking End-To-End Performance of AI-Based Chip Placement Algorithms"*, Wang et al., NeurIPS 2024; [`MIRALab-USTC/ChiPBench`](https://github.com/MIRALab-USTC/ChiPBench)) — post-route PPA placement evaluation in OpenROAD
- **CircuitOps** ([`NVlabs/CircuitOps`](https://github.com/NVlabs/CircuitOps)) — ML-for-EDA graph IR for OpenROAD
- **Awesome lists:** [`OSCC-Project/awesome-AIEDA-works`](https://github.com/OSCC-Project/awesome-AIEDA-works), [`awesome-ai4eda`](https://github.com/awesome-ai4eda)

**Accelerator modeling, energy & thermal:**
- **Timeloop & Accelergy:** [`Accelergy-Project/timeloop-python`](https://github.com/Accelergy-Project/timeloop-python), [`Accelergy-Project/accelergy`](https://github.com/Accelergy-Project/accelergy)
- **SCALE-Sim v3:** [`scalesim-project/scale-sim-v3`](https://github.com/scalesim-project/scale-sim-v3) (cycle-accurate systolic array + memory hierarchy simulator)
- **HotSpot:** [`uvahotspot/HotSpot`](https://github.com/uvahotspot/HotSpot) (2D/3D chip & chiplet thermal modeling)

**LLM / MoE / All-SRAM / MXFP4 architecture papers:**
- **Groq TSP (LPU):** *"Think Fast: A Tensor Streaming Processor"* (Abts et al., ISCA 2020) & *"Answer Fast"* (ISCA 2022) — deterministic, compiler-scheduled all-SRAM inference (blueprint for NeonBolt SRAM)
- **WaferLLM** (He et al., 2025) — distributed on-chip SRAM + 2D mesh `MeshGEMM`/`MeshGEMV` for multi-die/wafer-scale inference
- **FlightLLM** (Zeng et al., FPGA 2024) — always-on-chip decode & sparse/quantized bandwidth optimization
- **OCP Microscaling (MX):** *"Microscaling Data Formats for Deep Learning"* (Rouhani et al., ISCA 2023) — specification behind MXFP4 (`E2M1` + `E8M0`)
- **KV cache quantization:** **KIVI** (Liu et al., ICML 2024), **KVQuant** (Hooper et al., NeurIPS 2024), **GEAR** (Ge et al., 2024) — 2–4 bit KV compression for `2×–4×` longer contexts in the same SRAM/HBM budget
- **Attention & serving:** **FlashAttention-1/2/3** & **Flash-Decoding** (Dao et al., 2022–2024; split-K parallel online-softmax reduction for single-stream decode), **PagedAttention / vLLM** (Kwon et al., SOSP 2023), **Speculative Decoding** (Leviathan et al., ICML 2023; Chen et al., 2023 — verifying `K=2..4` draft tokens in one weight read for external-memory NeonBolt)
