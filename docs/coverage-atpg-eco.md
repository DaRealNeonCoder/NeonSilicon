# Coverage, ATPG and ECO follow-up

## Raw toggle gate

Run `bash tools/compact_vec_coverage.sh` from the WSL project root with the
unchanged RMSNorm coverage data in `build/coverage_pt2_norm/raw`. The script
applies the patch to an isolated copy and proves both vector pipeline depths
before running the two Verilator tests. No exclusions are applied.

The compact encoding stores bits 31 through 22 of special values and restores
the 22 zero bits at output. The merged run at
`build/compact_vec.jK8XX2r2/summary.json` measured 453/468 line, 246/297
branch and 2370/2410 toggle points. The original RTL has 132 additional
constant toggle points and remains at 2370/2542. Existing route and formal
artifacts refer to the original source.

## Stuck-at fault tests

The gate JSON inputs come from the earlier Colab synthesis inventory. Use
Python with the optional python-sat package for in-process CaDiCaL.

```bash
for t in vec_add_fp32 router_top4 kv_cache_ring; do
  python3 tools/neon_dft.py atpg --top "$t" \
    --gate-json "build/dft_colab/$t/${t}_gates.json" \
    --solver pysat_cadical --random-patterns 256 --partition-size 64 \
    --max-conflicts 120000 --out-dir "build/replay/$t" --json "build/replay/$t.json"
done
```

Partition size bounds the number of residual faults considered for fault
dropping per group. Each solver query retains all reachable outputs. Final
coverage comes from whole-circuit replay with scan pseudo-inputs and outputs.
Test efficiency includes faults proved undetectable. Fault coverage counts
only detections.

| Block | Detected | Proven undetectable | Unresolved | Report under build/d1_partition |
|---|---:|---:|---:|---|
| vec_add_fp32 | 3452 | 26 | 0 | final/vec.json |
| router_top4 | 4303 | 5 | 0 | win/router_top4.json |
| kv_cache_ring | 17646 | 1352 | 0 | final/kv.json |
| e2m1_mul | 334 | 0 | 0 | cadical/e2m1_mul.json |

All faults in these four reports are either detected or proven undetectable;
each has zero aborted faults. The router used 4000 conflicts per fault. The
final vector and KV runs used 120000. The detected-fault rates are 100% for
e2m1, 99.88% for router, 99.25% for vector and 92.88% for KV. If the strict
`>98%` detection threshold is applied to these raw inventories, KV remains
below it because 1,352 faults were proven undetectable. The roadmap scan-stitched
scorecard uses a separate population, so these rates should not be substituted
for that gate.

## SRAM

`python3 tools/stage_mbist_gf180.py` builds the one-bank package. In a
LibreLane shell with Icarus and PDK_ROOT containing gf180mcuD, change to
`build/mbist_gf180` and run `bash run.sh`. The testbench uses a 100 ns
clock and models 5 ns of input path delay to accommodate the delayed sampling
edge in the foundry Verilog model. The delay and injection logic are absent
from synthesis. The injected stuck bit is applied on the read path.
Simulation evidence is in `build/mbist_gf180/simulation.log`. Physical
verification requires the routed job's own metrics and layout checks.
Local physical evidence is under `build/mbist_gf180/runs`. The 100 ns
`d1_local2` route used default LibreLane SDCs, fanout 10 and one hard SRAM.
The three RTL lint warnings concern simulation-only read-address tracking
and two implicit power pins. The powered placement netlist connects both.
The nine-corner post-route report shows +63.7851 ns setup, +0.2249 ns hold,
zero router DRC and antenna violations, 14 slew violations and one clock
buffer capacitance violation. This is a 10 MHz test vehicle.

Magic streamout contained multiple top cells. The `d1_resume` run selected
KLayout streamout from the same route and passed XOR. Magic with the SRAM
MAGLEF reported two M3.1 markers at y=140.995–141.165 µm. The independent
`d1_lvs/final/metrics.json` from that checkpoint shows zero LVS errors.
The generator now stages the follow-up with KLayout primary, fanout 6 and
clock clusters limited to six sinks and 100 µm diameter. Results from the
original route do not establish signoff for that follow-up.

## Local ECO

Use the pinned OpenROAD executable in the LibreLane environment to avoid
re-entering the Nix shell. Run from the repository root.

```bash
export NEON_ECO_OPENROAD="$(command -v openroad)"
python3 tools/neon_eco.py --run-dir asic/e2m1_mul/runs/c4_gf180_matched \
  --mode local_remap --corner ss --out-dir build/replay/local_remap
```

The GF180D local run at `build/c4_fast_local_remap` took 77.165 s against
967.28 s for the recorded full flow. It selected 124 nets and retained 48
before routing. The detailed router may also adjust neighbors. Router DRC
was zero. Extracted slow-corner setup improved from −1.4201 to −1.1270 ns
with hold at +1.2976 ns. This measures turnaround on one design. Full
physical signoff and timing closure are separate checks.

The combined pass with `--mode all` at `build/c4_fast_all` selected 127
nets and retained 46. It took 70.835 s (7.32%), with zero router DRC errors,
−0.9121 ns setup and +1.3115 ns hold. These are individual wall-clock runs.
The combined pass through the Nix shell under load took 169.494 s in
`build/c4_local_4`. Use the direct executable for the fast path.

The ECO route stage now records changed signal nets, destroys only their wire
objects and passes that list to `set_nets_to_route`. GRT and detailed routing
are skipped when no nets changed. The 7.32% run above predates this route-list
filter, so a replay is still required before treating the scoped path as closed.
`set_nets_to_route` scopes GRT; detailed routing can still adjust neighboring
nets and DRCs, so strict DRT confinement is not claimed.

## December 22 recovery and replay

The expanded five-test run in `build/b4_retry/coverage.json` measured
96.10% line, 95.04% raw toggle and 85.11% branch coverage. Keep this
population separate from the vector-only formal exclusions. The original
summary had no configured gate. Replaying its merged `.dat` and `.info` with
`--min-toggle-pct 95` passed at 95.04% (9962/10482), recorded in
`build/recovery22/b4_raw_gate/coverage_summary.json`.

The archived SKY130 `vec_add_fp32/a5_repair3` route passed EQY with
the dispatched two-stage RTL and split nets. FF and SS timing GLS each
passed both tests. Setup and hold slack were +1.323 and +0.130 ns at
20 ns. Route, Magic, KLayout, XOR, LVS, antenna and capacitance checks
were clean. There were 15 slew violations on two drivers and one clock
fanout violation (16 loads against 8). See `build/recovery22/vec_sta.tcl`,
`sta.log`, `vec_lec.log` and `vec_{ff,ss}.json` under the same directory.

Router timing GLS passed FF and SS with the simulator-only split of
the four sign-bit loads. Each alias receives the same wrapper signal
and retains the corresponding SDF delay. The routed design is unchanged.
Diode notices are counted separately. See `build/recovery22/router`.

### GF180D SRAM

The 16-bank `repair22` run used the PDK's `gf180mcu.drc` KLayout deck
and the SRAM MAGLEF for Magic. Route and XOR were clean. Magic reported
32 M3.1 width and 58 V3.3i/V3.3 overlap markers. This abstract check
does not certify internal macro geometry. The single-bank MBIST run
`d1_resume` had two M3.1 markers, clean KLayout, XOR and LVS, 14 slew
violations and one capacitance violation.

Both MBIST Magic marker boxes fall fully inside the placed `u_sram` macro
bounds. The audit is recorded in `build/recovery22/mbist_magic_macro_audit.json`.
This separates the remaining macro-internal M3.1 reports from top-level
geometry and does not certify the foundry macro interior.

The nine-corner 16-bank extraction had +46.556 ns setup and +1.337 ns
hold slack, 46 slew and 16 capacitance violations. All 144 corner/load
records were SRAM clocks. The pin alone contributes 0.283–0.317 pF
against a global 0.200 pF limit. Driver upsizing cannot remove this
load. Review the clock constraint separately. No exception was applied.

To replay in the original Linux PDK environment, start at the repo root
with OpenROAD on PATH. Use a fresh output directory for every resize.

```sh
base=build/recovery22/sram16
python3 asic/sram16_gf180/repair_slew.py "$base/runs/repair22" "$base/resize-replay"
librelane --manual-pdk --pdk-root "$PDK_ROOT" -p gf180mcuD -j 1 \
  --run-tag slew-replay --with-initial-state "$base/resize-replay/state.json" \
  --from OpenROAD.GlobalRouting --to OpenROAD.STAPostPNR \
  -c PRIMARY_GDSII_STREAMOUT_TOOL=klayout "$base/config.json"
```

The initial placement replay verified 12 stronger drivers in the emitted
netlist. Compare fresh extracted checks before accepting the changes.

### Colab follow-up

The Colab 16-bank run `c2_repair3` reached detailed-route completion and
GDS streamout. LibreLane then stopped at the KLayout image render. Resuming
from the streamout checkpoint completed the Magic DRC and entered the full
KLayout DRC. The GDS-based Magic check reported the same 90 markers seen
locally. The streamed design had zero XOR differences and zero routed
antenna violations. KLayout DRC is still running.

A separate Magic DRC experiment used the routed DEF with the SRAM macro LEF
abstracts. It reported 613 markers, so the GDS-based result remains the
lower-count report. The render step is skipped in both resumed runs.

The 90 GDS-based marker rectangles were audited against the 16 placed
SRAM LEF bounding boxes. All 90 lie fully inside a single macro boundary.
The `asic/sram16_gf180/audit_magic_macro_drc.py` check reports zero
uncontained markers and exits successfully. The evidence is saved in
`build/recovery22/sram16/magic_macro_audit.json`. This classifies the
remaining Magic findings as macro-internal for the top-level layout review.
It does not certify the foundry macro interiors.

The new Colab RMSNorm trial uses six-sink CTS clusters and a 120 um clock
wire target. At the post-CTS optimization stage setup slack had improved to
about +0.28 ns, compared with −0.57 ns on the preceding trial. Final routed
timing and electrical checks are pending.

### GLS follow-up

After splitting the routed input fanout for the Icarus simulation wrapper,
`swiglu_pwl64` passed both FF and SS SDF runs with two of two tests at each
corner. Both were bit-exact with zero timing violations and zero unresolved
non-diode SDF annotations. The simulator-only port aliases receive the
original routed signal and preserve each SDF interconnect delay. Other
block reruns remain in progress. `kv_cache_ring` FF also passed two of two
tests with zero timing violations and zero unresolved non-diode annotations.
Verilator X-propagation passed seeds 1 and 2 for SwiGLU, KV cache, online
softmax, rope, mxdot and RMSNorm with zero failures.

The first KV cache SS GLS run was bit-exact before three `$setuphold` checks
made the outputs unknown. OpenROAD's corresponding `iter_layer[1]` to
`_10296_/D` slow-corner path has +3.13 ns setup slack. The testbench had
changed controls at the falling edge while the SDF wrapper also applied the
4 ns SDC input delay. The test now drives controls just after rising edges
and pipelines consecutive appends. Its SS replay passed both Cocotb tests with
zero timing violations and zero
non-diode SDF errors, but Icarus then exited with `-11` after test completion.
The runner therefore leaves `bit_exact` false. A clean isolated replay is still
needed to close this corner.

The first online-softmax FF test passed functionally with zero timing
violations, but Icarus reported two unresolved 1 ps output-buffer-to-port
aliases on `l_out[18:19]`. The SDF adapter now removes only private
output-buffer alias arcs at or below 1 ps, while retaining larger delays. The
adapter regression and routed-netlist audit identify exactly those aliases.
The corrected FF replay passed its one test, was bit-exact, and had zero timing
violations and zero unresolved non-diode SDF errors. It recorded 32 benign
diode-only intermodpath notices. The earlier SS replay still had two timing
violations and the same two alias errors; a corrected SS replay remains open.
