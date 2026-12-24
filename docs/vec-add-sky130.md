# FP32 residual adder SKY130 verification

`vec_add_fp32` defaults to a single output register. `PIPE_STAGES=2` adds
an elastic register between significand addition and normalization. Both
configurations can accept one operation per cycle when the output can advance.
The two-stage configuration adds one cycle of latency on an empty pipeline.

The first two-stage route improved worst setup slack from −6.069 ns to
−1.123 ns at a 20 ns period. Its critical path started at the intermediate
sum register. The revised normalizer uses a five-level leading-zero search
over a padded significand. A sentinel makes an all-zero input return 27.
The formal tests check the new search against a priority scan for every
27-bit input. The exponent clamp and subtraction run in parallel. A second
assertion checks that the five-bit shift and resulting exponent match the
original calculation for every input significand and exponent.

## Routed results

All runs used a 20 ns clock and 20% I/O delay. The selected two-stage layout
used 4,525 standard cells occupying 29,159.2 µm² on a 54,446.8 µm² die.

| Design | Worst setup slack | Worst hold slack |
| --- | ---: | ---: |
| Original one stage | −6.069 ns | +0.399 ns |
| Original two stages | −1.123 ns | +0.180 ns |
| Two stages with tree LZC | −1.227 ns | +0.183 ns |
| Two stages with tree LZC and parallel exponent clamp | −0.912 ns | +0.160 ns |
| Parallel exponent clamp with 1.5 ns setup repair margin | −0.373 ns | +0.159 ns |
| Parallel exponent clamp with 2.3 ns setup repair margin | +0.764 ns | +0.163 ns |

The selected route passed setup and hold at all nine corners with zero
Magic DRC, KLayout DRC, LVS and antenna violations. The slow corner still
reported up to 255 max-slew violations. All four SymbiYosys jobs and the
routed Icarus golden-model test passed. Local GDS, netlist and nine-corner
metrics are in `build/sky130-signoff/vec-add-pipe2-50mhz`. The netlist SHA-256
is `be815ffa5726a56824a823bd152f7cd994a1b0eaa86a22e8f0f3285efa2b48c9`.

The margin trials resumed the same checkpoint after antenna repair. The
`pipe2.json` overlay now sets the selected margin for a fresh run. To repeat
the resumed trial, use `--from OpenROAD.ResizerTimingPostGRT` with
`--with-initial-state` pointing to the post-antenna-repair `state_out.json`.

## Reproduce

From the repository root in WSL, build the two-stage configuration with the
same 20 ns period and 20% I/O delay used by the original route.

```bash
bash asic/librelane.sh librelane -p sky130A -j 1 -c DRT_THREADS=4 --run-tag pipe2-50mhz \
    asic/vec_add_fp32/config.json asic/vec_add_fp32/pipe2.json
```

After `source env.sh`, run the golden-model tests for both RTL configurations
and the four SymbiYosys jobs.

```bash
SIM=verilator python3 -m pytest -q tb/test_vec_add_fp32.py
SIM=icarus python3 -m pytest -q tb/test_vec_add_fp32.py
(cd formal && sby -f vec_add_fp32.sby)
```

For routed functional simulation, point `SKY130_MODELS` at the PDK's
`sky130A/libs.ref/sky130_fd_sc_hd/verilog` directory. Set
`VEC_ADD_FP32_NETLIST` to either configuration's unpowered post-route
netlist and select the pytest entry that accepts a netlist.

```bash
VEC_ADD_FP32_NETLIST="$PWD/asic/vec_add_fp32/runs/pipe2-50mhz/final/nl/vec_add_fp32.nl.v" \
    python3 -m pytest -q tb/test_vec_add_fp32.py::test_vec_add_fp32
```

The Icarus test compares 23 directed and 1,000 seeded FP32 additions and
their `out_last` tags against the Python model. The seeded test uses 35%
output backpressure. Gate simulation uses the PDK cell models without SDF
annotation. Use the LibreLane post-route STA reports for timing.

The two-stage formal check starts in reset and uses a depth-two reference
queue for `in_last`. It proves the relationship between accepted and
emitted transactions, the `in_ready` capacity contract, two-cycle latency
from an empty pipeline, and stable valid output data during backpressure.
The equivalence check proves both RTL configurations return the same bits
and tags for arbitrary operands with an always-ready consumer, accounting
for the extra cycle. Model-based simulation checks the arithmetic contract
and covers backpressure with seeded input streams.

## Part 2 A5 — 50 MHz DRV closure attempt (2026-12-16)

A full nine-corner LibreLane 3.0.17 run (`asic/vec_add_fp32/runs/vec_clean50`)
with `USE_SLANG: true` and `SYNTH_PARAMETERS: ["PIPE_STAGES=2"]` in
`asic/vec_add_fp32/config.json` closed setup and hold at 50 MHz and cut the
remaining DRV violations:

| Metric | Previous (`pipe2_slew45`) | `vec_clean50` |
| --- | ---: | ---: |
| Worst setup slack | +1.287 ns | +1.046 ns |
| Worst hold slack | +0.155 ns | +0.177 ns |
| Setup violations | 0 | 0 |
| Hold violations | 0 | 0 |
| Max-slew violations | 48 | 61 |
| Max-cap violations | 0 | 0 |
| Max-fanout violations | 117 | 1 |

The run used `SYNTH_STRATEGY: "DELAY 2"`, `FP_CORE_UTIL: 45`,
`PL_TARGET_DENSITY_PCT: 55`, `MAX_FANOUT_CONSTRAINT: 10`,
`MAX_TRANSITION_CONSTRAINT: 0.75`, resizer setup margins 0.25 / 2.3 ns,
`DESIGN_REPAIR_MAX_SLEW_PCT: 20`, `RUN_POST_GRT_DESIGN_REPAIR: false`,
`GRT_DESIGN_REPAIR_MAX_SLEW_PCT/CAP_PCT: 10`, and
`RUN_HEURISTIC_DIODE_INSERTION: false`. Magic DRC, KLayout DRC, LVS, XOR
and antenna checks all reported 0 violations across the nine corners.

Remaining open: 61 max-slew violations in the slow corners (`max_ss_100C_1v60`
61; other corners 0) and 1 max-fanout violation — so the A5 "0 slew"
target is not yet met. Runs that raised `DESIGN_REPAIR_MAX_SLEW_PCT` to 45
(with `MAX_FANOUT_CONSTRAINT` 8-10) entered a non-converging
`RepairDesignPostGPL` buffering loop and exhausted the 3.5 GB WSL memory
budget, so the lower repair cap is kept.

Reproduce:

```bash
bash asic/librelane.sh librelane -p sky130A -j 1 -c DRT_THREADS=2 \
    --run-tag vec_clean50 asic/vec_add_fp32/config.json
```

### Post-global-route repair follow-up (2026-12-17)

The `vec_codex_grt25` run enabled post-global-route design repair and raised
its slew margin to 25%. It completed after resuming detailed routing when
WSL memory became available. Nine-corner extracted setup and hold were clean
(worst +0.822634 ns and +0.175382 ns), as were route DRC, Magic/KLayout DRC,
LVS, XOR and antenna checks. Electrical signoff remained open: 60 max-slew
violations, one max-fanout violation, and zero max-cap violations. Compared
with `vec_clean50`, the slew count improved by one but worst setup margin fell
from +1.046 ns. The experiment was not adopted.

The fanout violation is the CTS root `clkbuf_0_clk/X` (16 loads versus the
10-load constraint). The worst reported slew is `_2424_/Y`, 1.385 ns versus
the 0.75 ns limit. These observations motivate targeted repair rather than a
global increase to the early design-repair margin.

A separate slow-corner `neon_eco.py --mode drv --slew-margin 15` experiment
timed out after 300 seconds without producing a repaired ODB or post-ECO
metrics. It therefore provides no evidence of closure.

```bash
bash asic/librelane.sh librelane -p sky130A -j 1 -c DRT_THREADS=2 \
    -c RUN_POST_GRT_DESIGN_REPAIR=true -c GRT_DESIGN_REPAIR_MAX_SLEW_PCT=25 \
    --run-tag vec_codex_grt25 asic/vec_add_fp32/config.json
```
