# Rechecking the benchmark matrix

Each measured pair has a metrics file here. The snapshot retains the original local paths. The archive contains the selected run's metrics and the subset of LibreLane's resolved settings needed to identify the design, clock, variant and flow. The exporter replaces non-finite values for unused corners with JSON null. The ASAP7 files combine global and detailed routing metrics with SPEF-based TT, SS and FF timing.

From the repository root, verify the archived measurements without installing the PDKs.

```bash
python3 tools/neon_bench_suite.py verify --snapshot docs/benchmark-suite.json --evidence-root docs/evidence/b5
```

The verifier re-extracts every PPA field, checks the run tags and compares coverage. Local collection prefers the newest completed run with recorded design identity and clock over a metrics-only copy. To refresh from a machine with all the physical runs available, use the following commands.

```bash
python3 tools/neon_bench_suite.py collect -o docs/benchmark-suite.json --evidence-root docs/evidence/b5
python3 tools/neon_scorecard.py
python3 tools/neon_scorecard.py --verify
```

## Conditions and limitations

- The matrix records measurements even when timing or design checks fail. LibreLane Fmax uses the run clock and worst setup slack. For ASAP7 the matrix uses the TT Fmax metric and minimum setup and hold slack over three corners. These frequencies are not directly comparable across flows.
- The ASAP7 runs used OpenROAD 26Q4-3996-g3fbf01d660, Yosys 0.71+77, the pinned ORFS assets, four threads and a 2,400 ps clock. Reproduce with `bash tools/route_grid.sh sdram_ctrl vec_add_fp32 weight_dma_burst mxdot_fma` after setting OPENROAD. The FMA uses read_verilog to avoid an unroutable ground net generated from unused bits with Slang. The adder uses PIPE_STAGES=2. Burst DMA uses DATA_W=32 and MAX_OUTSTANDING=4. ASAP7 DRC is the final detailed router count. LVS and power are unavailable for these runs.
- The IHP FMA ran in Colab with LibreLane 3.0.17 and PDK revision `c4b8b4e5e7a05f375cca3815d51b3a37721fbf5c`. Overrides were `-c FP_CORE_UTIL=30 -c PL_TARGET_DENSITY_PCT=40 -c DRT_THREADS=2`. The run reported 9.3071 ns setup slack and 0.1581 ns hold slack.
- The GF180 vector adder used a 20 ns clock and a 3 ns transition limit. Its initial repair flow stalled. The measured run resumed after CTS with post-CTS and post-global-route timing repair disabled. Setup slack was −23.177 ns and LibreLane returned a setup error after writing final metrics. The IHP vector adder has 39 maximum slew violations. The selected SKY130 adder has 213 Magic and 49 KLayout markers. Benchmark DRC sums the reported counts. The individual run section of the scorecard uses their maximum.
- The default GEMM tile uses 8 tokens and 16 rows. The [Colab synthesis log](gemm-size.rpt) records 696,990 generic cells and 4,781 MB peak memory before ABC. It came from `yosys -m slang -p "read_slang --top mxdot_gemm_tile rtl/mx/mxdot_gemm_tile.sv; synth -top mxdot_gemm_tile -noshare -noabc; stat"`. This sizing run contributes no physical PPA to the matrix.

## Full-size runs

The snapshot determines which runs finished. These settings document the attempts and apply to any resulting measurements.

- GPT-OSS ASAP7 uses `THREADS=2 ASAP7_TIMING_ECO=0 bash tools/route_grid.sh gpt_oss_top` with the original 2,400 ps constraint. This skips timing repair and useful skew.
- GPT-OSS SKY130 in Colab resumes from the post-CTS STA checkpoint of `b5_colab` under run tag `b5_colab_route`. The overrides are `-c RUN_POST_CTS_RESIZER_TIMING=false -c RUN_POST_GRT_RESIZER_TIMING=false -c DRT_THREADS=2`. The first repair attempt still had 359 violating endpoints after 700 iterations.
- The SKY130 run wrote final extracted metrics before LibreLane returned deferred setup and hold errors. The 20 ns target gave −15.4386 ns setup slack and −0.1436 ns hold slack. Magic and KLayout DRC and LVS reported zero errors. One antenna violation remains. The 28.2178 MHz estimate uses the worst setup slack.
- GPT-OSS IHP metrics come from `55-openroad-stapostpnr/state_out.json`. The exported metrics are from that native OpenROAD step, and its SHA-256 is recorded in [the IHP timing evidence](ihp-top-sta.json). Setup slack reached −10.5936 ns at the slow corner and hold slack reached −0.1917 ns at the fast corner. The run stopped during IR-drop analysis. IR drop, Magic DRC and LVS are unavailable for this pair. The router reported zero DRC and antenna violations.
- Attempts to continue past PNR restarted Magic DRC from `08-magic-drc/state_in.json`. That check did not finish before the WSL runtime stopped. The matrix records the completed post-route measurement and leaves LVS unavailable.
- The GPT-OSS GF180 run in a separate CPU Colab session uses tag `b5_gf_top`, the same 20 ns clock, utilization and density, two routing threads, a 3 ns transition constraint and the same timing repair settings. LibreLane revision `64ef80802d3d189b476636d2a6b17888c03304ee` uses gf180mcuD PDK revision `54435919abffb937387ec956209f9cf5fd2dfbee`.
- GF180 wrote final metrics before returning deferred setup and hold errors. Setup slack was −54.5638 ns and hold slack was −0.0694 ns. The 13.4113 MHz estimate uses the worst setup slack. Magic DRC and LVS reported zero errors, KLayout DRC was unavailable, and one antenna violation remains.
- The full-size LibreLane GEMM configuration at `asic/mxdot_gemm_tile/config.json` keeps the default 8 tokens and 16 rows. With the respective PDK roots, `librelane --manual-pdk --pdk-root "$PDK_ROOT" -p "$PDK" -j 1 --to Verilator.Lint asic/mxdot_gemm_tile/config.json` reported zero errors, warnings, timing constructs and inferred latches for sky130A, gf180mcuD and ihp-sg13g2. LibreLane writes a final metrics file even for this limited run. The benchmark collector requires positive physical area before counting a LibreLane measurement.
- The Colab GEMM ASAP7 retry uses Yosys 0.62 with `abc -D 300 $ASAP7_COMB_ARGS -fast` after the original ABC map failed. The full 8 × 16 tile then completed global placement at iteration 543. [OpenROAD reported an allocation failure](gemm-placement.rpt) immediately afterwards under an 8,600,000 KiB virtual memory limit. This does not establish that the whole VM ran out of physical memory.
- The next attempt reuses that mapped netlist, limits placement and global routing to TT, and skips timing and design repair. It runs OpenROAD with two threads. Final extracted timing still requires TT, SS and FF. To reproduce from RTL in a Linux subshell with the same tools, run

  ```bash
  (
    ulimit -s 16384
    export THREADS=2 MALLOC_ARENA_MAX=2 ASAP7_TIMING_ECO=0
    export ASAP7_GEMM_FAST=1 ASAP7_ROUTE_TT_ONLY=1
    bash tools/route_grid.sh mxdot_gemm_tile
  )
  ```

### GEMM repair diagnosis and retry

The single-corner run passed placement but stayed at iteration 0 of `repair_design` with 1,240,776 remaining drivers for more than seven hours. Three [stack samples](gemm-stacks.rpt) showed active delay calculation. Two reached `rsz::RepairDesign::repairNet` within the sampled depth. The samples do not establish deadlock. The Colab copy also lacked the timing ECO guard. Disabling timing ECOs alone would still leave both design repair calls enabled.

The next run reuses the full mapped netlist. To reproduce from RTL with the updated repository scripts, use the following settings in a fresh Linux shell.

```bash
(
  ulimit -s 16384
  ulimit -v 11500000
  export THREADS=2 MALLOC_ARENA_MAX=2 ASAP7_GEMM_FAST=1
  export ASAP7_ROUTE_TT_ONLY=1 ASAP7_TIMING_ECO=0 ASAP7_REPAIR_DESIGN=0
  bash tools/route_grid.sh mxdot_gemm_tile
)
```

The design repair flag defaults to 1. Setting it to 0 skips placement and post-global-route electrical repair, which can leave slew, capacitance and fanout violations. The routing cache key includes both repair settings. The `placed-*.odb` checkpoint under `build/global-route/mxdot_gemm_tile` captures the design before legalization. It does not include the timing libraries or constraints and contributes no measurement to the scorecard. The final timing analysis still uses extracted TT, SS and FF.

### Resuming GEMM from global routing

The repair-disabled retry completed clock-tree synthesis and global routing. OpenROAD wrote a global database and routing guide before it was killed. The Colab cgroup reported no OOM event, so the cause is not established. The saved output feeds a recovery run that regenerates global metrics and continues with detailed routing.

```bash
THREADS=1 bash tools/route_checkpoint.sh mxdot_gemm_tile --resume-global path/to/restart-directory
```

The script checks the design identity, rebuilds metrics from the saved database and guide, then runs detailed routing in a fresh process. Checkpoints under `build/restart` include checksums for reuse. Detailed routing, SPEF extraction and TT, SS and FF timing still have to finish before publication. The floorplan counts in this path come from restored placement. The intermediate stages do not establish timing closure.

## Commercial comparison

- The commercial ADP comparison remains `unavailable_no_commercial_license`.
